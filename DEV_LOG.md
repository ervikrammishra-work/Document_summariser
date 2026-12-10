# Development Log

## Day 1

- Date: 2026-12-10
- Time spent: <!-- Fill in manually -->
- Git initialized: Yes
- uv project initialized: Yes
- Python environment: 3.11
- Virtual environment: `.venv`
- Dependencies: Day 1 runtime and pytest dependencies installed
- Completed tasks:
  - Project initialization
  - `pyproject.toml` configured
  - `.gitignore` and environment template created
  - Initial project documentation created
  - Modular Stage 2 package directories created

## Stage 2

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added package initializers for the backend application, API, schemas, services, ingestion, utilities, and tests
- Created data directories for uploads, processed JSON, and samples
- No FastAPI or ingestion behavior has been implemented yet

## Stage 3

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added Pydantic settings for application metadata and ingestion configuration
- Added minimal FastAPI routes for `/` and `/api/health`
- Verified `/`, `/api/health`, and `/openapi.json` over a running local server
- Focused API test result: 2 passed

## Stage 4

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added structured extraction models and PDF, DOCX, and TXT loaders
- Added scanned-PDF warning and corruption, empty-file, and unsupported-format handling
- Loader and API test result: 9 passed

## Stage 5

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added reusable text cleaning that preserves paragraph boundaries and punctuation
- Added tests for whitespace, control characters, paragraph boundaries, and line breaks

## Stage 6

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added fixed-size and recursive chunking implementations
- Added `cl100k_base` token counting and chunk metadata

## Stage 7

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added SHA-256 hashing and local JSON pipeline storage
- Duplicate detection is based on the full file hash
- Pipeline test result: 18 passed across pipeline and prior component tests

## Stage 8

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added document upload, list, retrieval, and chunks endpoints
- Added multipart upload support and 20 MB file-size validation
- API test suite result: 19 passed across implemented stages

## Stage 9

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added an original TXT sample document
- Added the chunking experiment script for the four requested configurations
- Actual experiment results are written to `data/processed/chunking_experiment.json` and `data/processed/chunking_experiment.csv`
- Replaced the sample with an original 4,996-word document
- Both strategies were rerun with identical token-size and token-overlap configurations

## Stage 10

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Full suite result: 23 passed
- Warnings: 5 PyMuPDF/Swig dependency deprecation warnings

## Audit corrections

- Fixed-size and recursive chunking now use `cl100k_base` tokens consistently
- Added 384-token/50-token overlap as the existing Day 1 benchmark configuration; it is not a MiniLM compatibility guarantee
- Corrected the documented MiniLM limit: the Sentence Transformers default is 256 tokens, not 512
- Documented the initial Day 2 configuration as 220 MiniLM WordPiece tokens with 40 tokens of overlap
- Scheduled MiniLM tokenizer integration and oversized-chunk validation for the start of Day 2
- Added corrupted-DOCX, invalid-configuration, Unicode, content-preservation, and token-limit tests
- Verified the five warnings originate from SWIG-generated PyMuPDF types; no unsafe dependency downgrade or warning suppression was applied

## Stage 11

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added Mermaid ingestion architecture
- Updated README with setup, execution, API, testing, and limitations
- Updated technical decisions and bug log

## Next

The next approved stage will begin only after explicit approval.
