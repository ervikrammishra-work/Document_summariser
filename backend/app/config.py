from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from typing import Annotated


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"
    upload_dir: Path = Path("data/uploads")
    processed_dir: Path = Path("data/processed")
    max_file_size: int = Field(default=20 * 1024 * 1024, gt=0)
    supported_file_formats: Annotated[list[str], NoDecode] = ["pdf", "docx", "txt"]
    default_chunk_size: int = Field(default=384, gt=0)
    default_chunk_overlap: int = Field(default=50, ge=0)
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, gt=0)
    embedding_max_sequence_length: int = Field(default=256, gt=0)
    embedding_chunk_size: int = Field(default=220, gt=0)
    embedding_chunk_overlap: int = Field(default=40, ge=0)
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, gt=0)
    qdrant_path: Path = Path("data/qdrant")
    qdrant_collection_name: str = "documind_chunks"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-20b"
    llm_timeout_seconds: float = Field(default=30, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_temperature: float = Field(default=0, ge=0, le=2)
    llm_max_output_tokens: int = Field(default=1024, gt=0)
    rag_top_k: int = Field(default=5, ge=1, le=100)
    rag_context_token_budget: int = Field(default=3000, gt=0)
    chat_history_max_turns: int = Field(default=5, ge=0)
    dense_candidate_k: int = Field(default=20, ge=1, le=100)
    sparse_candidate_k: int = Field(default=20, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=0)
    fusion_top_k: int = Field(default=15, ge=1, le=100)
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    reranker_candidate_k: int = Field(default=15, ge=1, le=100)
    reranker_batch_size: int = Field(default=8, ge=1)
    reranker_device: str = "cpu"

    @field_validator("supported_file_formats", mode="before")
    @classmethod
    def parse_supported_formats(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().lower().lstrip(".") for item in value.split(",") if item.strip()]
        return value


settings = Settings()
