from dataclasses import dataclass
from typing import Protocol

from transformers import AutoTokenizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
MAX_SEQUENCE_LENGTH = 256
DEFAULT_CONTENT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40


class EmbeddingTokenizerError(ValueError):
    """Raised when embedding tokenization or chunk configuration is invalid."""


class TokenizerProtocol(Protocol):
    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
    ) -> list[int]: ...


@dataclass(frozen=True)
class TokenizationStats:
    content_tokens: int
    special_tokens: int
    sequence_tokens: int


class MiniLMTokenizer:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_sequence_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        self.model_name = model_name
        self.max_sequence_length = max_sequence_length
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.special_token_count = int(
            self._tokenizer.num_special_tokens_to_add(pair=False)
        )

    def count_content_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(
            self._tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
            )
        )

    def stats(self, text: str) -> TokenizationStats:
        content_tokens = self.count_content_tokens(text)
        return TokenizationStats(
            content_tokens=content_tokens,
            special_tokens=self.special_token_count,
            sequence_tokens=content_tokens + self.special_token_count,
        )

    def validate_text(self, text: str) -> TokenizationStats:
        stats = self.stats(text)
        if stats.sequence_tokens > self.max_sequence_length:
            raise EmbeddingTokenizerError(
                f"Text requires {stats.sequence_tokens} sequence tokens, "
                f"which exceeds the MiniLM limit of {self.max_sequence_length}."
            )
        return stats

    def validate_chunk_configuration(
        self,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        if chunk_size <= 0:
            raise EmbeddingTokenizerError("Chunk size must be greater than zero.")
        if chunk_overlap < 0:
            raise EmbeddingTokenizerError("Chunk overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise EmbeddingTokenizerError(
                "Chunk overlap must be smaller than chunk size."
            )
        if chunk_size + self.special_token_count > self.max_sequence_length:
            raise EmbeddingTokenizerError(
                f"Chunk size plus {self.special_token_count} special tokens "
                f"exceeds the MiniLM limit of {self.max_sequence_length}."
            )
