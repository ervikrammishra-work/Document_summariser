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

## Day 2 embedding tokenization

The current Day 2 implementation loads the Hugging Face tokenizer associated with `sentence-transformers/all-MiniLM-L6-v2`.

- Embedding dimension: 384
- Effective Sentence Transformers sequence limit: 256 tokens
- Default content chunk size: 220 WordPiece tokens
- Default overlap: 40 WordPiece tokens
- BERT special-token allowance: 2 tokens

The MiniLM chunker validates chunk configuration and sequence length before embedding. It rejects oversized text instead of silently truncating it. Day 1 `cl100k_base` chunks remain available as preprocessing benchmarks but are not embedding-tokenized by that tokenizer.

## Day 2 embedding generation

The embedding service loads all-MiniLM-L6-v2 on CPU, encodes text in batches, and normalizes vectors for cosine similarity.

- Embedding dimension: 384
- Default batch size: 32
- Device: CPU
- Empty, malformed, non-finite, wrong-row-count, and wrong-dimension embeddings are rejected

## Day 2 vector storage

Day 2 uses a persistent local Qdrant database in `data/qdrant/`. The `documind_chunks` collection stores 384-dimensional cosine vectors and document/chunk metadata. Generated vector data is excluded from Git.

## Day 2 semantic retrieval

Retrieval encodes the query with the same MiniLM model and searches normalized vectors in Qdrant. An optional `document_id` payload filter restricts results to one uploaded document. Cosine similarity is also available as a direct NumPy utility.

## Day 2 API

- `GET /api/embeddings/model` reports the embedding model and limits.
- `POST /api/embeddings/index/{document_id}` generates and stores embeddings for an ingested document.
- `POST /api/retrieval/search` accepts `query`, `top_k`, and optional `document_id`.

## Day 2 retrieval experiments

The benchmark dataset is at `datasets/retrieval_benchmark.json`. Run:

```bash
uv run python scripts/test_embeddings.py
uv run python scripts/evaluate_retrieval.py
```

Actual output is saved in `results/day2/`. The benchmark is document-filtered and currently reports 1.0 Recall@1, Recall@3, Recall@5, and MRR across 6 original queries. This is a reproducibility baseline, not evidence of general retrieval quality.

## Audit benchmark and metric formulas

The audit benchmark contains 30 AI-generated annotations marked `preliminary_unverified`; manual review is required.

- Direct factual: 8
- Paraphrased: 8
- Technical terminology: 5
- Numerical: 4
- Challenging overlapping terminology: 5

Precision@K = relevant items in the top K / retrieved items in the top K.

Recall@K = relevant items in the top K / all relevant items.

Hit Rate@K = 1 if at least one relevant item is in the top K, otherwise 0.

MRR = mean(1 / rank of the first relevant item).

Example with ranked results `[A, B, C, D, E]` and relevant items `{C, E}`:

- Precision@3 = 1/3
- Recall@3 = 1/2
- Hit Rate@3 = 1
- RR = 1/3

Actual comparative preliminary results are stored in `results/day2/retrieval_comparative_preliminary.json` and `.csv`. The previous six-query historical results remain unchanged.

Observed on this benchmark:

- In filtered retrieval, Recall@10 reached 1.0 and MRR reached 0.8042.
- Chunk sizes 64, 128 and 220 produced the same MRR of 0.7667 at this dataset scale.
- Overlap 0 and 40 produced MRR 0.7994; overlap 20 produced 0.7667.
- Semantic retrieval outperformed simple keyword matching in both filtered and all-document runs.
- All-document results were lower than document-filtered results for both strategies.

These findings are preliminary and annotation status must be reviewed manually.

## Current limitations

- No embeddings or vector database
- No LLM or retrieval
- No OCR for scanned PDFs
- JSON is temporary local storage
- No frontend

## Day 3: Groq generation and basic RAG

Set `GROQ_API_KEY` in a local `.env` file. The repository intentionally does not
contain credentials. Existing ingestion and retrieval APIs start and work without
an API key; generation endpoints return a configuration error until one is set.

The default generation model is `openai/gpt-oss-20b`. Groq is a hosted inference
API: the system prompt sets assistant behavior, the user message supplies the
question, and optional history supplies earlier conversational turns. Temperature
controls randomness, token counts measure input/output text units, and the context
window limits the complete prompt. Structured outputs constrain JSON formatting;
they do not prove that facts are grounded in uploaded documents.

The baseline and RAG endpoints are:

- `POST /api/chat/baseline` - general-knowledge control with no document evidence
- `POST /api/chat/rag` - MiniLM retrieval, source context construction, Groq
  generation, and deterministic citation validation

Example RAG request:

```bash
curl -X POST http://127.0.0.1:8000/api/chat/rag \
  -H "Content-Type: application/json" \
  -d '{"question":"What is a primary key?","top_k":5}'
```

Context uses temporary `[S1]`, `[S2]`, and similar identifiers. These map only to
selected retrieved chunks. Citations include actual document and chunk metadata,
and page numbers are retained only when the source chunk has a real page number.
The context builder uses `cl100k_base` for a documented estimate and reserves
512 tokens for instructions, question, history, and output. It includes complete
chunks only; it never truncates a chunk silently.

Live API smoke test:

```bash
GROQ_API_KEY=<your-local-key> uv run python scripts/test_llm.py
```

Generation benchmark comparison:

```bash
uv run python scripts/compare_generation.py --resume
```

Live calls are intentionally kept outside `pytest`. The deterministic suite mocks
external services and does not require credentials.

## Day 3 audit and live verification

The Groq SDK is installed and deterministic tests cover missing authentication,
network failures, rate limits, malformed structured responses, fabricated citations,
empty evidence, and follow-up query rewriting.

Live Groq verification passed. The configured model was
`openai/gpt-oss-20b`; the smoke test returned valid structured JSON, used 320
total tokens, finished with `stop`, and took 2.716 seconds.

The benchmark used two indexed TXT evidence documents derived from the existing
sample: `day3_sample_part1.txt` and `day3_sample_part2.txt`. Their scopes are
recorded in `datasets/generation_benchmark.json`.

Actual 30-case comparison results:

- Baseline exact match: 0.0
- Baseline mean token F1: 0.07958
- Baseline mean latency: 1.08045 seconds
- Baseline P95 latency: 2.85196 seconds
- Baseline API failure rate: 6.67% (2 of 30 cases)
- Baseline token consumption: 13,205 tokens
- RAG exact match: 0.03333 (1 of 30)
- RAG mean token F1: 0.37808
- RAG mean latency: 1.84853 seconds
- RAG P95 latency: 4.41479 seconds
- RAG API failure rate: 0%
- RAG token consumption: 41,829 tokens
- RAG citation validity: 100%
- RAG correct refusal rate: 100%
- RAG false refusal rate: 8.70%

The benchmark at `datasets/generation_benchmark.json` contains 30 preliminary,
AI-generated and manually unverified cases. Run the resumable comparison after
validating a local key and providing an indexed document:

```bash
uv run python scripts/compare_generation.py --document-id <id> --resume
```

The export is written to `results/day3/generation_comparison.json` and
`results/day3/generation_comparison.csv`.
