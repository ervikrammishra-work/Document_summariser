# Bug Log

## Stage 8

- **Issue:** FastAPI raised `RuntimeError: Form data requires "python-multipart" to be installed` while registering the upload endpoint.
- **Cause:** The multipart parser dependency was not included in the initial runtime dependencies.
- **Fix:** Installed `python-multipart` with uv and reran API tests.

## Stage 9

- **Issue:** Running `scripts/test_ingestion.py` directly failed to import `backend`.
- **Cause:** Python's script directory, rather than the project root, was used as the import path.
- **Fix:** Added the project root to `sys.path` before importing application modules.

## Chunking audit

- **Issue:** Fixed-size chunking advanced by characters while recursive chunking measured tokens.
- **Cause:** The fixed-size implementation used `chunk_size` and `chunk_overlap` directly against string character offsets.
- **Fix:** Reimplemented fixed-size windows and overlap using `cl100k_base` token counts and added binary-search boundary helpers.

## Corrupted DOCX handling

- **Issue:** An invalid DOCX test raised `zipfile.BadZipFile` instead of `DocumentLoadError`.
- **Cause:** The loader did not include the ZIP parser exception in its corruption handling.
- **Fix:** Added `BadZipFile` to the DOCX exception handler.

## Dependency warnings

- **Finding:** The five warnings are PyMuPDF/PyMuPDF-layout runtime deprecation warnings for SWIG-generated `SwigPyPacked`, `SwigPyObject`, and `swigvarlink` types.
- **Assessment:** They occur inside the installed binary dependency, not in DocuMind application code. They do not indicate an application crash or incorrect extraction behavior.
- **Action:** No dependency downgrade or warning suppression was applied because it would introduce an unverified compatibility change. The warnings remain visible for later package assessment.

## MiniLM sequence-limit documentation

- **Issue:** Day 1 documentation incorrectly described the all-MiniLM-L6-v2 effective limit as 512 tokens.
- **Cause:** The underlying BERT architecture's 512 positional embeddings were confused with the Sentence Transformers configuration's default `max_seq_length`.
- **Correction:** The Sentence Transformers default is 256 tokens. The initial Day 2 configuration will use 220 MiniLM WordPiece tokens with 40-token overlap.
- **Remaining risk:** `cl100k_base` counts are not MiniLM WordPiece counts. Oversized MiniLM chunks can be silently truncated unless Day 2 integrates and validates against the real tokenizer.

## Day 2 tokenizer validation

- **Finding:** The real Hugging Face MiniLM tokenizer reports 2 special tokens for a single text sequence.
- **Risk addressed:** Configuration validation now rejects chunk-size-plus-special-token sequences above 256.
- **Test coverage:** Added real-tokenizer loading and focused validity tests.

## Sentence Transformers API warning

- **Issue:** The first embedding test used `get_sentence_embedding_dimension()`, which emitted a FutureWarning.
- **Fix:** Replaced it with the supported `get_embedding_dimension()` API.
- **Result:** The embedding test passes without the new deprecation warning.

## Local Qdrant concurrent clients

- **Issue:** Opening two Qdrant local clients against `data/qdrant` raised `AlreadyLocked`.
- **Cause:** The embeddings and retrieval routers independently initialized local Qdrant.
- **Fix:** Added a process-level singleton store used by both routers.
- **Result:** API tests pass with one local Qdrant client.

## Comparative benchmark CSV

- **Issue:** The initial comparative run failed at CSV export because result rows had different metric fields.
- **Fix:** CSV export now uses the union of all row field names.
- **Result:** JSON and CSV comparative outputs were generated.

## Day 3 environment parsing

- **Issue:** Live verification found a dotenv parse warning at the first `.env` line and configuration reported `GROQ_API_KEY` as unavailable.
- **Cause:** The local `.env` value is not in a parseable key/value format.
- **Required correction:** In the local `.env`, use `GROQ_API_KEY=gsk_your_key` or an ordinary correctly quoted string. Do not include extra prose or trailing text.
- **Security:** The key value is not printed or stored in repository code.

## Day 3 standalone script imports

- **Issue:** Running `scripts/test_llm.py` directly initially could not import `backend`.
- **Cause:** Python used the scripts directory as the import path.
- **Fix:** The script now adds the project root to `sys.path`.

## Day 3 strict structured output

- **Issue:** Live smoke generation returned HTTP 400 because Pydantic schemas did
  not set `additionalProperties:false` on every object.
- **Fix:** The Groq client now transforms Pydantic JSON schemas into strict Groq
  schemas by adding object constraints and required property lists.
- **Result:** Live structured output passed with valid JSON and `finish_reason=stop`.

## Day 3 benchmark throttling

- **Issue:** Initial benchmark passes recorded provider API failures as throttling
  reduced availability over the run.
- **Fix:** Added document discovery filtering, 10.2-second pacing, and resumable
  retries that do not reuse failed rows.
- **Result:** RAG reached 0% API failure over 30 cases. Two baseline calls remained
  failed after throttled retries: `gf-04` and `gf-15`.
