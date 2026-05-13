#!/usr/bin/env python3
"""
s3_pymupdf4llm_eval.py

Randomly sample N PDFs from an S3 bucket, parse each with pymupdf4llm
using a hybrid OCR strategy (native text extraction, falling back to
Tesseract OCR for pages without extractable text), and write the
resulting Markdown plus a per-run manifest to a mounted network drive
for evaluation.

Sample sizes are treated as nested supersets: sampling for sizes
{100, 500, 1000} draws one batch of 1000 once, then re-uses the first
500 / first 100 as deterministic subsets. This keeps cost down and
means the smaller samples are guaranteed subsets of the larger ones.
Pass independent draws if you need them by running multiple times
with different --seed values.

Typical usage:
    python s3_pymupdf4llm_eval.py \
        --bucket my-docs \
        --prefix incoming/2026/ \
        --sample-sizes 100 500 1000 \
        --output-root /mnt/eval/pymupdf4llm \
        --workers 8 \
        --seed 42

Requirements:
    pip install pymupdf pymupdf4llm boto3
    Tesseract installed system-wide; TESSDATA_PREFIX set if non-default.
    AWS credentials via the standard chain (env vars / SSO profile / IAM).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig

import pymupdf            # PyMuPDF
import pymupdf4llm

try:
    import pymupdf_layout
    HAS_PYMUPDF_LAYOUT = True
except ImportError:
    HAS_PYMUPDF_LAYOUT = False

logger = logging.getLogger("pymupdf4llm_eval")


# ---------------------------------------------------------------------------
# Environment loading
# ---------------------------------------------------------------------------

def load_env_file(env_path: Path | str = ".env") -> None:
    """Load environment variables from a .env file."""
    env_path = Path(env_path)
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"\'')
            if key and value:
                os.environ.setdefault(key, value)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class S3Object:
    key: str
    size: int
    etag: str


@dataclass
class FileResult:
    key: str
    size: int
    md_path: str
    status: str           # "ok" | "error" | "skipped"
    pages: int = 0
    ocr_pages: int = 0
    elapsed_s: float = 0.0
    error: str = ""


# ---------------------------------------------------------------------------
# S3 helpers
# ---------------------------------------------------------------------------

def make_s3_client(profile: str | None, region: str | None):
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    return session.client(
        "s3",
        region_name=region,
        config=BotoConfig(
            retries={"max_attempts": 5, "mode": "adaptive"},
            max_pool_connections=64,
        ),
    )


def list_pdfs(s3, bucket: str, prefix: str) -> list[S3Object]:
    """Page through the bucket once; filter on .pdf suffix client-side."""
    out: list[S3Object] = []
    paginator = s3.get_paginator("list_objects_v2")
    pages = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        pages += 1
        for obj in page.get("Contents", []):
            k = obj["Key"]
            if k.lower().endswith(".pdf"):
                out.append(S3Object(k, obj["Size"], obj["ETag"].strip('"')))
        if pages % 25 == 0:
            logger.info("Listed %d pages, %d PDFs so far", pages, len(out))
    logger.info("Listing complete: %d PDFs at s3://%s/%s", len(out), bucket, prefix)
    return out


def summarize_listing(objs: list[S3Object], prefix: str) -> dict:
    """
    Log + return a sanity-check summary of the listing: depth distribution
    and counts per first-level subdirectory under the search prefix.

    Sampling is uniform across the whole flat pool — files at every depth
    have equal selection probability — but the breakdown is useful to
    confirm that no part of the tree was silently missed (e.g. an IAM
    deny on one prefix). It also gets persisted to run.json so the
    population shape that produced the sample is recoverable later.
    """
    pfx_len = len(prefix)
    depths: Counter = Counter()
    first_level: Counter = Counter()
    for o in objs:
        rel = o.key[pfx_len:].lstrip("/")
        depths[rel.count("/")] += 1
        top = rel.split("/", 1)[0] if "/" in rel else "<root>"
        first_level[top] += 1

    logger.info("Depth distribution (relative to --prefix):")
    for d in sorted(depths):
        logger.info("  depth=%d  files=%d", d, depths[d])

    logger.info("First-level subdirectories (top 15 by count):")
    for name, n in first_level.most_common(15):
        logger.info("  %-50s  %d", name, n)
    if len(first_level) > 15:
        logger.info("  ... and %d more first-level subdirs", len(first_level) - 15)

    return {
        "depth_distribution": dict(sorted(depths.items())),
        "first_level_subdirs": dict(first_level),
        "n_first_level_subdirs": len(first_level),
        "max_depth": max(depths) if depths else 0,
    }


def safe_filename(key: str) -> str:
    """Convert S3 key to safe filename.

    Windows has a 260 character path limit. We truncate long keys but preserve
    the original filename for readability, and add a hash suffix for uniqueness.
    """
    import hashlib

    # Extract just the filename from the key
    filename = key.split("/")[-1]
    if not filename:
        filename = "document"

    # Remove the original extension (will add .md)
    if "." in filename:
        filename = filename.rsplit(".", 1)[0]

    # Truncate if too long, but keep readable portion + hash
    max_name_len = 120
    hash_val = hashlib.md5(key.encode()).hexdigest()[:8]

    if len(filename) > max_name_len:
        filename = filename[:max_name_len - len(hash_val) - 1]

    return f"{filename}_{hash_val}.md"


# ---------------------------------------------------------------------------
# Hybrid OCR conversion
# ---------------------------------------------------------------------------

# Per-page char threshold of native text below which we treat a page
# as scanned and OCR it. Tune for your corpus; 40 is conservative.
NATIVE_TEXT_THRESHOLD = 40


def hybrid_to_markdown(
    pdf_path: Path,
    ocr_lang: str,
    ocr_dpi: int,
) -> tuple[str, int, int]:
    """
    Hybrid extraction:
      1. Pull per-page chunks from pymupdf4llm using native text.
      2. For any page whose native text is below threshold (i.e. likely
         a scanned image), OCR that page via PyMuPDF's Tesseract bridge
         and substitute the OCR'd text into the markdown.

    Returns (markdown, total_pages, ocr_page_count).
    """
    doc = pymupdf.open(pdf_path)
    total = doc.page_count

    # Use pymupdf_layout for better layout analysis if available, otherwise fall back
    if HAS_PYMUPDF_LAYOUT:
        try:
            chunks = pymupdf_layout.to_markdown(
                doc,
                page_chunks=True,
                show_progress=False,
            )
        except Exception as e:
            logger.warning("pymupdf_layout failed, falling back to pymupdf4llm: %s", e)
            chunks = pymupdf4llm.to_markdown(
                doc,
                page_chunks=True,
                show_progress=False,
            )
    else:
        chunks = pymupdf4llm.to_markdown(
            doc,
            page_chunks=True,
            show_progress=False,
        )

    parts: list[str] = []
    ocr_pages = 0
    for i, chunk in enumerate(chunks):
        native = (chunk.get("text") or "").strip()
        if len(native) >= NATIVE_TEXT_THRESHOLD:
            parts.append(native)
            continue

        # Scanned or near-empty page -> OCR
        try:
            page = doc[i]
            tp = page.get_textpage_ocr(
                language=ocr_lang,
                dpi=ocr_dpi,
                full=True,
            )
            ocr_text = page.get_text("text", textpage=tp).strip()
            if ocr_text:
                parts.append(f"<!-- page {i+1}: ocr -->\n\n{ocr_text}")
                ocr_pages += 1
            else:
                parts.append(f"<!-- page {i+1}: empty -->")
        except Exception as e:
            parts.append(f"<!-- page {i+1}: ocr-failed: {e!s} -->")
            logger.warning("OCR failed on page %d of %s: %s", i, pdf_path.name, e)

    doc.close()
    md = "\n\n---\n\n".join(parts)
    return md, total, ocr_pages


# ---------------------------------------------------------------------------
# Per-file processing
# ---------------------------------------------------------------------------

def process_one(
    s3,
    bucket: str,
    obj: S3Object,
    files_dir: Path,
    ocr_lang: str,
    ocr_dpi: int,
) -> FileResult:
    started = time.monotonic()
    out_name = safe_filename(obj.key) + ".md"
    md_path = files_dir / out_name
    result = FileResult(
        key=obj.key, size=obj.size, md_path=str(md_path), status="ok",
    )

    # Resume-friendly: don't reprocess an existing non-empty output.
    if md_path.exists() and md_path.stat().st_size > 0:
        result.status = "skipped"
        result.elapsed_s = round(time.monotonic() - started, 2)
        return result

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        s3.download_file(bucket, obj.key, str(tmp_path))

        md, total, ocr_pages = hybrid_to_markdown(tmp_path, ocr_lang, ocr_dpi)
        result.pages = total
        result.ocr_pages = ocr_pages

        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")

        # Write Bedrock KB metadata sidecar
        metadata = {
            "metadataAttributes": {
                "source_s3_uri": f"s3://{bucket}/{obj.key}",
                "source_filename": Path(obj.key).name,
                "source_s3_prefix": str(Path(obj.key).parent),
                "page_count": total,
                "ocr_pages": ocr_pages,
                "extraction_method": "pymupdf4llm-hybrid",
                "ocr_language": ocr_lang,
                "extraction_dpi": ocr_dpi,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
        }
        metadata_path = md_path.parent / (md_path.name + ".metadata.json")
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.debug("Wrote metadata sidecar: %s", metadata_path.name)

    except Exception as e:
        result.status = "error"
        result.error = repr(e)
        logger.exception("Failed: %s", obj.key)
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    result.elapsed_s = round(time.monotonic() - started, 2)
    return result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_sample(
    s3,
    bucket: str,
    sample_objs: list[S3Object],
    run_dir: Path,
    workers: int,
    ocr_lang: str,
    ocr_dpi: int,
) -> list[FileResult]:
    files_dir = run_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    results: list[FileResult] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(
                process_one, s3, bucket, obj, files_dir, ocr_lang, ocr_dpi
            ): obj
            for obj in sample_objs
        }
        for i, fut in enumerate(as_completed(futures), start=1):
            r = fut.result()
            results.append(r)
            if i % 25 == 0 or i == len(futures):
                ok = sum(1 for x in results if x.status == "ok")
                err = sum(1 for x in results if x.status == "error")
                sk = sum(1 for x in results if x.status == "skipped")
                logger.info(
                    "[%s] %d/%d (ok=%d, err=%d, skipped=%d)",
                    run_dir.name, i, len(futures), ok, err, sk,
                )
    return results


def write_manifest(results: list[FileResult], out_dir: Path) -> None:
    fieldnames = [
        "key", "size", "md_path", "status",
        "pages", "ocr_pages", "elapsed_s", "error",
    ]
    csv_path = out_dir / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))

    # Write mapping of S3 keys to output filenames
    mapping = {}
    for r in results:
        filename = Path(r.md_path).name
        mapping[r.key] = {
            "output_filename": filename,
            "s3_key": r.key,
            "status": r.status,
            "pages": r.pages,
            "ocr_pages": r.ocr_pages,
        }
    mapping_path = out_dir / "s3_key_mapping.json"
    mapping_path.write_text(json.dumps(mapping, indent=2))

    summary = {
        "total": len(results),
        "ok": sum(1 for r in results if r.status == "ok"),
        "error": sum(1 for r in results if r.status == "error"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "total_pages": sum(r.pages for r in results),
        "total_ocr_pages": sum(r.ocr_pages for r in results),
        "total_bytes": sum(r.size for r in results),
        "total_elapsed_s": round(sum(r.elapsed_s for r in results), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote manifest + summary -> %s", out_dir)
    logger.info("Summary: %s", summary)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    load_env_file()

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--bucket", default=os.getenv("S3_BUCKET"),
                    help="S3 bucket name (env: S3_BUCKET)")
    ap.add_argument("--prefix", default=os.getenv("S3_PREFIX", ""),
                    help="S3 key prefix (env: S3_PREFIX, e.g. 'invoices/2026/')")
    ap.add_argument("--sample-sizes", nargs="+", type=int,
                    default=[100, 500, 1000],
                    help="Sample sizes (default: 100 500 1000). "
                         "Larger samples are supersets of smaller ones.")
    ap.add_argument("--output-root", default=os.getenv("OUTPUT_ROOT"), type=Path,
                    help="Network-drive path where results land (env: OUTPUT_ROOT, "
                         "e.g. /mnt/eval/pymupdf4llm).")
    ap.add_argument("--workers", type=int, default=int(os.getenv("WORKERS", 8)))
    ap.add_argument("--seed", type=int, default=int(os.getenv("SEED", 0)) or None,
                    help="RNG seed for reproducible sampling (env: SEED).")
    ap.add_argument("--ocr-lang", default=os.getenv("OCR_LANG", "eng"))
    ap.add_argument("--ocr-dpi", type=int, default=int(os.getenv("OCR_DPI", 300)))
    ap.add_argument("--aws-profile", default=os.getenv("AWS_PROFILE"))
    ap.add_argument("--aws-region", default=os.getenv("AWS_REGION"))
    ap.add_argument("--list-cache", type=Path, default=os.getenv("LIST_CACHE"),
                    help="Optional JSON file to cache the S3 listing (env: LIST_CACHE, "
                         "skip the paginate on rerun).")
    ap.add_argument("-v", "--verbose", action="store_true",
                    default=os.getenv("VERBOSE", "").lower() == "true")
    args = ap.parse_args()

    if not args.bucket or not args.output_root:
        ap.error("--bucket and --output-root are required (or set S3_BUCKET and OUTPUT_ROOT in .env)")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # Setup logging to both console and file
    log_format = "%(asctime)s %(levelname)s %(message)s"
    log_level = logging.DEBUG if args.verbose else logging.INFO

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(logging.Formatter(log_format))

    # File handler - log to run_TIMESTAMP.log in output root
    log_file = args.output_root / f"run_{run_id}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(logging.Formatter(log_format))

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    logger.info("Logging to %s", log_file)
    run_dir = args.output_root / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Run directory: %s", run_dir)

    # ---- 1. List S3 ----
    s3 = make_s3_client(args.aws_profile, args.aws_region)
    if args.list_cache and args.list_cache.exists():
        logger.info("Loading cached listing from %s", args.list_cache)
        all_keys = [S3Object(**d) for d in
                    json.loads(args.list_cache.read_text())]
    else:
        all_keys = list_pdfs(s3, args.bucket, args.prefix)
        if args.list_cache:
            args.list_cache.parent.mkdir(parents=True, exist_ok=True)
            args.list_cache.write_text(
                json.dumps([asdict(k) for k in all_keys])
            )
            logger.info("Cached listing to %s", args.list_cache)

    if not all_keys:
        logger.error("No PDFs found at s3://%s/%s — exiting.",
                     args.bucket, args.prefix)
        return 1

    listing_summary = summarize_listing(all_keys, args.prefix)

    # ---- 2. Sample (nested supersets) ----
    sizes = sorted(set(args.sample_sizes))
    rng = random.Random(args.seed)
    max_size = min(max(sizes), len(all_keys))
    full_sample = rng.sample(all_keys, max_size)

    (run_dir / "sample_order.json").write_text(
        json.dumps([asdict(s) for s in full_sample], indent=2)
    )

    # ---- 3. Process the full (largest) sample once ----
    largest_results = run_sample(
        s3, args.bucket, full_sample, run_dir,
        workers=args.workers,
        ocr_lang=args.ocr_lang,
        ocr_dpi=args.ocr_dpi,
    )
    by_key = {r.key: r for r in largest_results}

    # ---- 4. Per-sample manifests via nested prefix ----
    for n in sizes:
        n_eff = min(n, len(full_sample))
        subset = full_sample[:n_eff]
        subset_results = [by_key[o.key] for o in subset if o.key in by_key]
        sample_dir = run_dir / f"sample_{n_eff:06d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        write_manifest(subset_results, sample_dir)

    # ---- 5. Top-level run summary ----
    (run_dir / "run.json").write_text(json.dumps({
        "run_id": run_id,
        "bucket": args.bucket,
        "prefix": args.prefix,
        "sample_sizes": sizes,
        "seed": args.seed,
        "ocr_lang": args.ocr_lang,
        "ocr_dpi": args.ocr_dpi,
        "workers": args.workers,
        "native_text_threshold": NATIVE_TEXT_THRESHOLD,
        "population_size": len(all_keys),
        "max_sample": max_size,
        "listing": listing_summary,
    }, indent=2))

    logger.info("Done. Outputs under %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())