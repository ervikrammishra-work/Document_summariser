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
