from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    supported_file_formats: list[str] = ["pdf", "docx", "txt"]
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

    @field_validator("supported_file_formats", mode="before")
    @classmethod
    def parse_supported_formats(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip().lower().lstrip(".") for item in value.split(",") if item.strip()]
        return value


settings = Settings()
