# Seven-Day Roadmap

## Day 1: Document ingestion foundation

Set up the project, FastAPI application, loaders, cleaning, chunking, local JSON persistence, API endpoints, tests, and documentation.

## Day 2: Embeddings

Design the embedding interface and select a local or hosted embedding model.

Begin by integrating the actual `sentence-transformers/all-MiniLM-L6-v2` WordPiece tokenizer. Correctly account for the official Sentence Transformers `max_seq_length` of 256 tokens, including tokenizer special tokens. Adopt 220 WordPiece tokens with 40 tokens of overlap as the initial chunk configuration.

At the start of Day 2, add oversized-chunk validation and tests that fail rather than silently passing an over-limit chunk to embedding truncation. Preserve the existing Day 1 `cl100k_base` experiment files as preprocessing benchmarks; do not reinterpret or replace their measured results.

Day 2 now integrates MiniLM, normalized 384-dimensional embeddings, persistent local Qdrant storage, semantic search, document-specific filtering, and reproducible benchmark metrics. LLM answer generation remains outside scope.

The final audit adds 30 preliminary benchmark questions, metric verification, comparative retrieval experiments, reliability tests, and vector-store status reporting. No Day 3 functionality is included.

## Day 3: Vector storage

Store document embeddings in a vector database and implement metadata filtering.

## Day 4: Retrieval

Implement retrieval strategies and retrieval configuration.

## Day 5: Answer generation

Integrate an LLM, prompts, and source-grounded answer generation.

## Day 6: RAG evaluation

Evaluate retrieval and answer quality with a reproducible framework.

## Day 7: Frontend and final integration

Create the user interface, integrate end-to-end workflows, and prepare final documentation.

## Day 3 audit status

- Groq SDK, baseline generation, context construction, basic RAG, citations, and chat APIs are implemented
- Live smoke test and model availability verification passed
- Two split TXT benchmark documents were indexed
- 30-case baseline/RAG live comparison completed with actual provider measurements
- Remaining provider failures are limited to baseline cases `gf-04` and `gf-15`
- Generation benchmark and resumable comparison tooling are present
- Day 4 advanced retrieval and reranking work is not included
