from pydantic import BaseModel


class ExtractedSection(BaseModel):
    document_id: str
    document_name: str
    file_type: str
    page_number: int | None = None
    extracted_text: str
    section_index: int


class ExtractionResult(BaseModel):
    document_id: str
    document_name: str
    file_type: str
    sections: list[ExtractedSection]
    page_count: int | None = None
    warning: str | None = None


class DocumentChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    chunk_index: int
    text: str
    character_count: int
    token_count: int
    chunking_strategy: str
    tokenizer_name: str = "cl100k_base"
    content_token_count: int | None = None
    sequence_token_count: int | None = None


class DocumentUploadResponse(BaseModel):
    document_id: str
    document_name: str
    file_type: str
    file_size: int
    page_count: int | None = None
    total_characters: int
    total_tokens: int
    chunk_count: int
    processing_time: float
    status: str


class DocumentSummary(BaseModel):
    document_id: str
    document_name: str
    file_type: str
    file_size: int
    page_count: int | None = None
    chunk_count: int
    status: str
