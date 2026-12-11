# Day 1 Architecture

```mermaid
flowchart LR
    Client[API Client] --> Upload[POST /api/documents/upload]
    Upload --> Validate[Extension and Size Validation]
    Validate --> Hash[SHA-256 Hashing]
    Hash --> Duplicate{Duplicate?}
    Duplicate -->|Yes| Conflict[409 Conflict]
    Duplicate -->|No| Extract[Text Extraction]
    Extract --> Clean[Text Cleaning]
    Clean --> Chunk[Fixed or Recursive Chunking]
    Chunk --> Metadata[Metadata Generation]
    Metadata --> JSON[Local JSON Storage]
    JSON --> Results[Document and Chunk APIs]

    Results --> MiniLM[MiniLM WordPiece Chunking]
    MiniLM --> Embed[384-Dimensional CPU Embeddings]
    Embed --> Qdrant[Persistent Local Qdrant]
    Query[Retrieval Query] --> EmbedQuery[Normalized Query Embedding]
    EmbedQuery --> Qdrant
    Qdrant --> Ranked[Ranked Chunk Results]
```

## Components

- **API:** FastAPI routes for health and document operations.
- **Loader:** PyMuPDF, python-docx, and standard text extraction.
- **Cleaner:** Whitespace and control-character normalization.
- **Chunker:** Manual fixed-size chunking and LangChain recursive splitting.
- **Pipeline:** Hashes, extracts, cleans, chunks, and stores documents as JSON.
- **Storage:** Temporary local JSON in `data/processed/`.
