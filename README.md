# DocuMind AI

DocuMind AI is a final-year B.Tech project for document question answering using retrieval-augmented generation (RAG). Day 1 establishes the project environment and document-ingestion foundation.

## Day 1 scope

- FastAPI application skeleton
- PDF, DOCX, and TXT loading
- Text cleaning
- Fixed-size and recursive chunking
- Local JSON persistence
- Document upload and retrieval APIs
- Pytest coverage

Embeddings, vector databases, LLM integration, retrieval, evaluation, and frontend functionality are intentionally outside Day 1.

## Prerequisites

- macOS
- Git
- uv
- Python 3.11

## Setup

```bash
uv python install 3.11
uv sync
cp .env.example .env
```

## Development server

```bash
uv run uvicorn backend.app.main:app --reload
```

API documentation will be available at:

- Swagger UI: http://127.0.0.1:8000/docs
- OpenAPI: http://127.0.0.1:8000/openapi.json

## Tests

```bash
uv run pytest
```

The current suite covers PDF, DOCX, TXT, cleaning, fixed and recursive chunking, duplicate detection, health, and document APIs.

## API testing

Upload a TXT document:

```bash
curl -F "file=@data/samples/sample.txt" \
  "http://127.0.0.1:8000/api/documents/upload?chunk_size=384&chunk_overlap=50&chunking_strategy=recursive"
```

List documents:

```bash
curl http://127.0.0.1:8000/api/documents
```

## Chunking

Character-based chunking counts characters. Token-based chunking counts encoded tokens, so it is more predictable for model input limits. Day 1 now uses `cl100k_base` token counts consistently for fixed-size chunking, recursive chunking, overlap, and chunk metadata.

The official `sentence-transformers/all-MiniLM-L6-v2` Sentence Transformers configuration sets `max_seq_length` to **256 tokens**, even though its underlying BERT model has 512 positional embeddings. The Sentence Transformers default is the effective sequence limit for this model configuration.

`cl100k_base` is a GPT-family tokenizer. It is not the MiniLM tokenizer, so its token counts do not match MiniLM's lowercase BERT WordPiece token counts. A text that is within a `cl100k_base` limit can therefore exceed or underuse the MiniLM limit. MiniLM uses its own WordPiece vocabulary and lowercasing rules.

Day 1 retains its **384-token `cl100k_base` benchmark default**. It is not an embedding-safe configuration. The initial Day 2 plan is **220 MiniLM WordPiece tokens with 40 WordPiece tokens of overlap**. This leaves room below the 256-token Sentence Transformers limit for tokenizer boundaries and two special tokens.

Silent truncation is a significant risk if generated chunks are passed to an embedding tokenizer configured for truncation without validating the final MiniLM token length. A chunk can appear valid under `cl100k_base`, then be silently shortened. Day 2 will integrate the real tokenizer and validate that no chunk exceeds the configured limit.

The `1024-200` experiment configurations deliberately exceed the model limit and are for Day 1 chunking comparison only.

## Chunking experiment

The original sample contains 4,996 words. Run both strategies at identical token-based configurations:

```bash
uv run python scripts/test_ingestion.py
```

Actual measurements are stored in:

- `data/processed/chunking_experiment.json`
- `data/processed/chunking_experiment.csv`

These files report character lengths, token lengths, chunk counts, processing time, and boundary observations. They do not claim retrieval accuracy.

## Current limitations

- No embeddings or vector database
- No LLM or retrieval
- No OCR for scanned PDFs
- JSON is temporary local storage
- No frontend
