# PyMuPDFforBedrock

Parse files to .md for Bedrock Knowledge Base ingest using PyMuPDF4LLM with hybrid OCR support.

## Overview

`s3_pymupdf4llm_eval.py` randomly samples N PDFs from an S3 bucket, parses each with pymupdf4llm using a hybrid OCR strategy (native text extraction with fallback to Tesseract OCR for scanned pages), and writes the resulting Markdown plus a per-run manifest to a network drive for evaluation.

### Sampling Strategy

Sample sizes are treated as nested supersets: sampling for sizes `{100, 500, 1000}` draws one batch of 1000 once, then re-uses the first 500 / first 100 as deterministic subsets. This keeps cost down and ensures smaller samples are guaranteed subsets of larger ones. Pass independent draws by running multiple times with different `--seed` values.

### Listing Analysis

The script analyzes the S3 listing to provide insights into the population being sampled:
- **Depth Distribution**: Shows how files are distributed across directory levels
- **First-Level Subdirectories**: Lists the top 15 subdirectories by file count
- **Sanity Checks**: Helps confirm that no part of the tree was missed (e.g., due to IAM permission issues)

This information is logged during execution and persisted in `run.json` for post-run analysis.

## Requirements

- Python 3.8+
- pip packages:
  ```bash
  pip install -r requirements.txt
  ```
  Includes:
  - `pymupdf` - PDF processing
  - `pymupdf4llm` - LLM-optimized text extraction
  - `pymupdf-layout` - Improved page layout analysis (optional but recommended)
  - `boto3` - AWS S3 client
  - `botocore[crt]` - AWS credential provider support
- Tesseract OCR installed system-wide (for OCR fallback on scanned pages)
- `TESSDATA_PREFIX` environment variable set if Tesseract is installed in a non-default location
- AWS credentials configured via standard chain (environment variables, SSO profile, or IAM role)

## Configuration

The script supports three configuration methods (in order of precedence):
1. **Command-line arguments** (highest priority)
2. **Environment variables** (from `.env` file or shell)
3. **Defaults** (lowest priority)

### Option 1: `.env` File (Easiest)

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Edit `.env` with your values:

```env
# AWS Configuration
AWS_PROFILE=
AWS_REGION=

# S3 Configuration (required)
S3_BUCKET=my-bucket
S3_PREFIX=prefix/path/

# Output Configuration (required)
OUTPUT_ROOT=/path/to/output

# Tesseract OCR Configuration
TESSDATA_PREFIX=C:\Program Files\Tesseract-OCR\tessdata
OCR_LANG=eng
OCR_DPI=300

# Processing Configuration
WORKERS=1
SEED=42

# Optional: Cache S3 listing
LIST_CACHE=

# Logging
VERBOSE=false
```

Then run the script:

```bash
python s3_pymupdf4llm_eval.py
```

### Option 2: Command-line Arguments (Override .env)

Command-line arguments take precedence over `.env` values:

```bash
python s3_pymupdf4llm_eval.py \
    --bucket my-docs \
    --prefix incoming/2026/ \
    --sample-sizes 100 500 1000 \
    --output-root /mnt/eval/pymupdf4llm \
    --workers 8 \
    --seed 42
```

### Option 3: Shell Environment Variables

Set environment variables directly:

```bash
export S3_BUCKET=my-docs
export OUTPUT_ROOT=/mnt/eval/pymupdf4llm
python s3_pymupdf4llm_eval.py
```

## Usage

### Quick Start (using .env)

```bash
cp .env.example .env
# Edit .env with your S3 bucket, output path, and AWS credentials
python s3_pymupdf4llm_eval.py
```

### Basic Usage (CLI args)

```bash
python s3_pymupdf4llm_eval.py \
    --bucket my-bucket \
    --output-root /mnt/results
```

### Advanced Usage (with all options)

```bash
python s3_pymupdf4llm_eval.py \
    --bucket my-bucket \
    --prefix documents/invoices/ \
    --sample-sizes 100 500 1000 \
    --output-root /mnt/results \
    --workers 16 \
    --seed 42 \
    --ocr-lang eng \
    --ocr-dpi 300 \
    --aws-profile my-profile \
    --aws-region us-west-2 \
    --list-cache ./s3_listing.json \
    --verbose
```

## Arguments

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--bucket` | string | ✓ | | S3 bucket name |
| `--prefix` | string | | `""` | S3 key prefix (e.g., `invoices/2026/`) |
| `--sample-sizes` | int... | | `100 500 1000` | Sample sizes as nested supersets |
| `--output-root` | path | ✓ | | Output directory for results |
| `--workers` | int | | `8` | Number of concurrent workers |
| `--seed` | int | | `None` | RNG seed for reproducible sampling |
| `--ocr-lang` | string | | `eng` | Tesseract OCR language code |
| `--ocr-dpi` | int | | `300` | DPI for OCR processing |
| `--aws-profile` | string | | `None` | AWS profile name |
| `--aws-region` | string | | `None` | AWS region |
| `--list-cache` | path | | `None` | JSON file to cache S3 listing |
| `--verbose`, `-v` | flag | | `False` | Enable debug logging |

## Output Structure

Each run creates a timestamped directory under `output-root`:

```
run_20260513T142530Z/
├── run_20260513T142530Z.log           # Complete run log
├── run.json                           # Run metadata and configuration
├── sample_order.json                  # Order of sampled PDFs
├── files/                             # Extracted markdown + metadata
│   ├── Document_Name_a1b2c3d4.md
│   ├── Document_Name_a1b2c3d4.md.metadata.json
│   ├── Another_File_e5f6g7h8.md
│   ├── Another_File_e5f6g7h8.md.metadata.json
│   └── ...
├── sample_000100/
│   ├── manifest.csv                   # Results for 100-file sample
│   ├── summary.json                   # Statistics for 100-file sample
│   └── s3_key_mapping.json            # S3 key to filename mapping
├── sample_000500/
│   ├── manifest.csv
│   ├── summary.json
│   └── s3_key_mapping.json
└── sample_001000/
    ├── manifest.csv
    ├── summary.json
    └── s3_key_mapping.json
```

## Output Files

### manifest.csv
Contains per-file extraction results:
- `key`: S3 object key
- `size`: File size in bytes
- `md_path`: Path to output markdown file
- `status`: `ok`, `error`, or `skipped`
- `pages`: Total page count
- `ocr_pages`: Pages requiring OCR fallback
- `elapsed_s`: Processing time in seconds
- `error`: Error message if status is `error`

### summary.json
Aggregate statistics:
- `total`: Total files processed
- `ok`: Successfully processed
- `error`: Failed to process
- `skipped`: Already processed (resume mode)
- `total_pages`: Sum of all pages
- `total_ocr_pages`: Sum of OCR pages
- `total_bytes`: Sum of file sizes
- `total_elapsed_s`: Total processing time

### run.json
Run metadata and analysis:
- `run_id`: Unique timestamp-based run identifier
- `bucket`, `prefix`: S3 location
- `sample_sizes`: Requested sample sizes
- `seed`: RNG seed used
- `ocr_lang`, `ocr_dpi`: OCR configuration
- `workers`: Number of concurrent workers
- `native_text_threshold`: Character threshold for OCR fallback
- `population_size`: Total PDFs found
- `max_sample`: Largest sample drawn
- `listing`: Directory structure analysis of the S3 population:
  - `depth_distribution`: Files grouped by directory depth
  - `first_level_subdirs`: Count of files in each top-level subdirectory
  - `n_first_level_subdirs`: Total number of first-level subdirectories
  - `max_depth`: Maximum directory depth encountered

### s3_key_mapping.json
Maps S3 keys to output filenames for easy correlation:
```json
{
  "path/to/document.pdf": {
    "output_filename": "document_a1b2c3d4.md",
    "s3_key": "path/to/document.pdf",
    "status": "ok",
    "pages": 15,
    "ocr_pages": 3
  }
}
```
Useful for tracing any markdown file back to its original S3 location.

### run_TIMESTAMP.log
Complete run log including:
- All Python logging output
- Processing progress
- Warnings and errors
- OCR fallback information

### <filename>.md.metadata.json
Bedrock Knowledge Base metadata sidecar for each extracted document:
```json
{
  "metadataAttributes": {
    "source_s3_uri": "s3://bucket/path/to/document.pdf",
    "source_filename": "document.pdf",
    "source_s3_prefix": "path/to",
    "page_count": 15,
    "ocr_pages": 3,
    "extraction_method": "pymupdf4llm-hybrid",
    "ocr_language": "eng",
    "extraction_dpi": 300,
    "ingested_at": "2026-05-13T17:00:03.123456+00:00"
  }
}
```

**Fields:**
- `source_s3_uri` - Full S3 path to original PDF (enables source attribution)
- `source_filename` - Original document filename
- `source_s3_prefix` - S3 directory path (enables hierarchical filtering)
- `page_count` - Total pages in PDF
- `ocr_pages` - Pages that required OCR fallback
- `extraction_method` - Method used (pymupdf4llm-hybrid)
- `ocr_language` - OCR language code
- `extraction_dpi` - DPI used for OCR
- `ingested_at` - ISO 8601 timestamp

These files enable:
- **Bedrock KB Integration**: Upload alongside `.md` files to enable filterable retrieval
- **Source Attribution**: Trace retrieved chunks back to original S3 PDFs
- **Debugging**: Understand extraction metadata for each document

## Bedrock Knowledge Base Integration

This script produces output ready for AWS Bedrock Knowledge Bases:

1. **Markdown Files** (`.md`) - Extracted document content
2. **Metadata Sidecars** (`.md.metadata.json`) - Bedrock-compatible metadata

### To ingest into Bedrock KB:

1. Upload all files from the `files/` directory to an S3 bucket accessible to Bedrock
2. Configure Bedrock Knowledge Base to:
   - Use the S3 location as data source
   - Enable metadata extraction from `.metadata.json` files
3. Bedrock will automatically:
   - Parse markdown content for retrieval
   - Index metadata attributes for filtering
   - Enable source attribution back to original S3 PDFs

### Filtered Retrieval Example:

```python
# Query with metadata filter to documents from specific S3 prefix
response = bedrock_client.retrieve(
    knowledgeBaseId=kb_id,
    retrievalConfiguration={
        "vectorSearchConfiguration": {
            "filter": {
                "equals": {
                    "key": "source_s3_prefix",
                    "value": "path/to/documents"
                }
            }
        }
    },
    text="What is in these documents?"
)
```

## Filename Handling

Output markdown files use the original document names with a hash suffix for uniqueness:
- **Original S3 key**: `folder/subfolder/My Document Name.pdf`
- **Output filename**: `My Document Name_a1b2c3d4.md`

The hash suffix (8 characters) ensures:
- Unique filenames even if multiple PDFs have the same name
- Ability to correlate output files back to S3 keys via `s3_key_mapping.json`
- Windows path length compatibility (max 260 characters)

## Hybrid OCR Strategy

The script uses a two-stage extraction approach:

1. **Native Text Extraction**: Uses pymupdf4llm (with optional pymupdf-layout for better layout analysis) to extract text directly from PDFs
2. **OCR Fallback**: For pages with less than 40 characters of native text (scanned images), falls back to Tesseract OCR

This hybrid approach:
- Maximizes accuracy for text-based PDFs
- Handles scanned documents gracefully
- Keeps OCR costs low by only processing necessary pages
- Falls back gracefully if pymupdf-layout is not installed

## Resume Mode

If a run is interrupted, the script will skip already-processed files (those with non-empty markdown output). Rerun with the same output directory to resume processing remaining PDFs.

## Tips

- **Tesseract Setup**: Set `TESSDATA_PREFIX` in `.env` once; no need to repeat it each run
- **Single Worker for Network Drives**: Use `WORKERS=1` if writing to network drives (avoids thread safety issues with Tesseract/Leptonica)
- **Reproducible Sampling**: Use `--seed` or `SEED` in `.env` for reproducible sampling across runs
- **Faster Reruns**: Use `--list-cache` to cache S3 listing and skip pagination on subsequent runs
- **Resume Processing**: Rerun with the same output directory to resume interrupted processing
- **Logging**: Complete logs automatically saved to `run_TIMESTAMP.log` in output directory
- **Find Files**: Use `s3_key_mapping.json` in each sample directory to correlate output files to S3 locations
