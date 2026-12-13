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

## Day 2 Stage 1

- Status: Complete
- Repository audit confirmed the existing FastAPI ingestion implementation and 23 passing tests
- Installed Sentence Transformers 6.3.0 and Qdrant Client 1.20.0
- NumPy 2.4.6 was already installed
- Verified the official MiniLM Sentence Transformers configuration reports `max_seq_length: 256`
- No embedding, vector-store, or retrieval implementation has been added yet

## Day 2 Stage 2

- Status: Complete
- Added package boundaries for embeddings, vector storage, and retrieval
- Added initial embedding and retrieval Pydantic schemas
- Verified package imports and retained the 23-test Day 1 baseline

## Day 2 Stage 3

- Status: Complete
- Loaded the real MiniLM Hugging Face WordPiece tokenizer
- Verified 2 special tokens for `[CLS]` and `[SEP]`
- Added 220-content-token/40-overlap embedding-compatible chunking
- Added oversized-text and invalid-configuration validation
- Full suite result: 27 passed

## Day 2 Stage 4

- Status: Complete
- Added a CPU-only Sentence Transformers model wrapper
- Verified real MiniLM embeddings are 384-dimensional normalized NumPy vectors
- Added batch-size, shape, finite-value, and empty-text validation
- Full suite result: 28 passed

## Day 2 Stage 5

- Status: Complete
- Added persistent local Qdrant collection creation
- Added metadata-bearing chunk upserts and document deletion
- Added point-count verification and collection dimension checks
- Full suite result: 29 passed

## Day 2 Stage 6

- Status: Complete
- Added direct NumPy cosine similarity
- Added Qdrant semantic search and document-ID filtering
- Full suite result: 31 passed

## Day 2 Stage 7

- Status: Complete
- Added embedding model metadata and document-index endpoints
- Added semantic retrieval endpoint
- Added a process-level shared Qdrant store to avoid local-storage lock conflicts
- Full suite result: 33 passed

## Day 2 Stage 8

- Status: Complete
- Added an original six-query retrieval benchmark
- Ran real MiniLM and temporary-Qdrant retrieval
- Actual benchmark: MRR 1.0, Recall@1 1.0, Recall@3 1.0, Recall@5 1.0
- Actual JSON and CSV results saved under `results/day2/`
- Full suite result: 34 passed

## Day 2 Stage 9

- Status: Complete
- Final suite result: 34 passed
- Existing five PyMuPDF SWIG deprecation warnings remain dependency-internal
- No new Sentence Transformers, Qdrant, NumPy, or tokenizer API warnings remain
- Secrets, uploads, processed JSON, and Qdrant storage are excluded from Git

## Day 2 Stage 10

- Status: Complete
- Updated architecture documentation with embeddings, Qdrant, and retrieval
- Updated AI usage and Day 2 scope
- Added the ignored Qdrant data-directory placeholder
- Verified the five warnings originate from SWIG-generated PyMuPDF types; no unsafe dependency downgrade or warning suppression was applied

## Stage 11

- Status: Complete
- Time spent: <!-- Fill in manually -->
- Added Mermaid ingestion architecture
- Updated README with setup, execution, API, testing, and limitations
- Updated technical decisions and bug log

## Day 2 final audit

- Status: Complete
- Expanded benchmark coverage to 30 preliminary, unverified questions
- Added and manually example-tested Precision@K, Recall@K, Hit Rate@K and MRR
- Ran Top-K, chunk-size, chunk-overlap, keyword/semantic and document-filter experiments
- Added Qdrant persistence, reindex, duplicate, deletion, isolation, empty-store and failure tests
- Added index status reporting
- Full suite final result: 41 passed
- Added comparative benchmark JSON and CSV outputs

## Next

The next approved stage will begin only after explicit approval.

## Day 3 audit

- Status: Implementation complete; live provider and benchmark verification completed
- Full deterministic suite: 56 tests passed
- Groq SDK: `groq==1.7.0`
- Added baseline LLM, RAG pipeline, context construction, citation validation, structured output schemas, conversation history, query rewriting, chat APIs, live smoke script, benchmark dataset, and resumable comparison export
- Identified and fixed standalone script import behavior
- Identified comma-separated Pydantic list parsing for `SUPPORTED_FILE_FORMATS`
- Live smoke test passed with 320 total tokens and a 2.716-second generation latency
- Indexed benchmark documents: 43 and 112 MiniLM chunks for the two split evidence files
- Live comparison: RAG 0% API failures, 100% citation validity, 100% correct refusal, 8.70% false refusal
- Baseline 6.67% API failures; two remaining failures were `gf-04` and `gf-15`
- Actual JSON/CSV exports are stored under `results/day3/`
