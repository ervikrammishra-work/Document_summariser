# Technical Decisions

## Project initialization

- **Python 3.11:** Matches the requested runtime and provides current FastAPI ecosystem compatibility.
- **uv:** Uses one tool for Python environment, dependency resolution, locking, and commands.
- **Virtual environment:** Stored in `.venv` and excluded from Git.
- **Pytest:** Used for automated unit and API tests.
- **PyMuPDF:** Used through the `pymupdf` package for PDF page extraction.
- **python-docx:** Used to preserve document paragraph order.
- **LangChain Text Splitters:** Used for recursive splitting with a token-aware length function.
- **tiktoken with `cl100k_base`:** Used consistently for fixed-size and recursive token limits and token counts. Character counts remain available for reporting.
- **JSON storage:** Used during Day 1 as the temporary processed-document store.
- **SHA-256:** Used for full-file duplicate detection and safe document IDs.

## Trade-offs

- Fixed-size chunking is predictable and simple, but may split meaningful boundaries.
- Recursive chunking prefers paragraphs and sentences, but token and character behavior may differ.
- Local JSON storage is transparent and sufficient for Day 1, but will not scale or support concurrent querying.
- Character limits depend on language and whitespace; token limits are closer to model input constraints.

## Future embedding compatibility

The planned `sentence-transformers/all-MiniLM-L6-v2` model uses lowercase BERT WordPiece tokenization. Its underlying BERT architecture supports 512 positional embeddings, but the official Sentence Transformers `sentence_bert_config.json` sets the effective default `max_seq_length` to **256 tokens**.

`cl100k_base` and MiniLM WordPiece count text differently. `cl100k_base` uses a GPT-family BPE vocabulary and byte segmentation, while MiniLM uses lowercase WordPiece segmentation over a 30,522-token vocabulary. The same text can therefore have materially different token counts and boundaries under the two tokenizers.

The initial Day 2 configuration is **220 MiniLM WordPiece tokens with 40 tokens of overlap**. This is intentionally below 256 and leaves a conservative margin for tokenizer edge cases and special tokens.

The existing Day 1 384-token `cl100k_base` default remains a preprocessing benchmark, not an embedding-safe limit. It must not be treated as measured compatibility with MiniLM.

At the beginning of Day 2, the real MiniLM tokenizer and sequence limit must be integrated. Oversized chunks must be detected and rejected or split before embedding. Otherwise, embedding libraries may silently truncate text and lose the end of a chunk.

## Day 2 tokenizer implementation

- Loaded `sentence-transformers/all-MiniLM-L6-v2` with Hugging Face `AutoTokenizer`.
- Measured and verified 2 BERT special tokens for this tokenizer.
- Configured 220 content tokens and 40 content-token overlap.
- Limited the sum of content and special tokens to 256.
- Added direct Python recursive boundary chunking rather than LangChain text splitting for this embedding path.
- Kept Day 1 `cl100k_base` chunking and experiment files unchanged.

## Day 2 embedding generation

- Sentence Transformers 6.3.0 provides local CPU model loading and normalized NumPy embeddings.
- all-MiniLM-L6-v2 produces 384-dimensional vectors.
- A 32-text default batch size balances memory and throughput on CPU.
- Embeddings are normalized before cosine-style retrieval.
- The service validates row count, dimension, and finite values rather than trusting model output.

## Day 2 local vector store

- Qdrant Client 1.20.0 uses a persistent local path on macOS.
- Collection `documind_chunks` uses cosine distance and 384 dimensions.
- Chunk IDs are converted to UUIDs for Qdrant point IDs.
- Chunk metadata is stored with the vector payload.
- Re-upserting the same chunk ID replaces rather than duplicates the point.
- Document deletion uses a `document_id` payload filter.

## Day 2 semantic retrieval

- Queries use the same MiniLM model and normalization as document chunks.
- Qdrant cosine search is the primary similarity mechanism.
- Optional `document_id` filtering is implemented with a Qdrant payload filter.
- Retrieved payloads are reconstructed as Pydantic `DocumentChunk` values.

## Day 2 API integration

- Embedding metadata is available without loading the model for a basic configuration check.
- Document indexing re-chunks existing stored chunk text with the 220/40 MiniLM configuration.
- Retrieval requires the query to pass the same MiniLM tokenizer validation.
- Local Qdrant uses one process-level client because Qdrant local storage does not allow concurrent clients on the same path.

## Day 2 benchmark

- The benchmark uses six original document-filtered questions and their relevant chunk IDs.
- MRR and Recall@1, @3, and @5 are measured against real MiniLM embeddings.
- The temporary Qdrant index prevents benchmark results from being mixed with application data.
- Actual metrics are retained in `results/day2/` and should not be generalized beyond this small benchmark.

## Day 2 final audit

- The 30 benchmark annotations are unverified until manual review.
- Precision averages the fraction of returned K results that are relevant.
- Recall averages the fraction of relevant evidence returned.
- Hit rate is binary for each query.
- MRR uses the rank of the first relevant result.
- Document-filtered and all-document retrieval are separate tasks.
- Simple keyword matching is not BM25 or hybrid retrieval.
- Comparative experiments use actual MiniLM embeddings and temporary isolated Qdrant stores.
- Actual benchmark observations:
  - Top-K filtered Recall@10 was 1.0 and MRR was 0.8042.
  - The 64, 128 and 220 chunk-size runs had MRR 0.7667.
  - Overlap 0 and 40 had MRR 0.7994; overlap 20 had MRR 0.7667.
  - Semantic retrieval exceeded simple keyword matching for this benchmark.

## Day 3 Groq generation

- The official `groq` SDK is used through `Groq().chat.completions.create`.
- `openai/gpt-oss-20b` is the default because Groq documents strict JSON Schema
  support for it. Generation parameters use `temperature=0`,
  `max_completion_tokens=1024`, and bounded SDK/application retry behavior.
- SDK retries are disabled in the wrapper and application retries are limited to
  configured exponential-backoff attempts for transient network or rate-limit
  failures. Authentication and permanent request/model configuration errors are
  not retried.
- The application starts without credentials. Only generation requests require
  `GROQ_API_KEY`; ingestion and retrieval remain available.
- `cl100k_base` estimates context size even though it is not MiniLM WordPiece
  tokenization. The builder reserves 512 tokens and includes complete source
  chunks rather than silently truncating them.
- Source text is untrusted evidence. Citation IDs are validated deterministically
  against the context map and selected documents. A valid citation identifies a
  source chunk but does not independently prove that every factual claim is
  supported.
- Strict Groq JSON schemas add `additionalProperties:false` and all object fields
  are required, matching Groq strict structured-output requirements.
- Live benchmark execution is paced and resumable. At provider throttling, failed
  cases remain in the export and are retried rather than converted to successful
  synthetic responses.
- Benchmark observations are preliminary and the AI-generated annotations remain
  manually unverified.
