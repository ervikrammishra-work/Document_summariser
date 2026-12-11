from pydantic import BaseModel, Field


class EmbeddingModelInfo(BaseModel):
    model_name: str
    embedding_dimension: int = Field(gt=0)
    effective_max_sequence_length: int = Field(gt=0)
    tokenizer_type: str
    device: str


class EmbeddingResult(BaseModel):
    chunk_id: str
    document_id: str
    vector: list[float]


class EmbeddingBatchResult(BaseModel):
    document_id: str
    embedding_count: int
    embedding_dimension: int
    normalized: bool
