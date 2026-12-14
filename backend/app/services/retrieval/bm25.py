import math
import re
import time
from collections import Counter

from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.retrieval import RetrievalResult


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than zero.")
        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one.")

        self.k1 = k1
        self.b = b
        self._chunks: dict[str, DocumentChunk] = {}
        self._term_counts: dict[str, Counter[str]] = {}
        self._document_lengths: dict[str, int] = {}
        self._document_frequencies: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._average_document_length = 0.0
        self.last_search_latency = 0.0
        self.document_count = 0

    def calculate_idf(self, term: str) -> float:
        return self._idf.get(term.lower(), 0.0)

    def build_index(self, chunks: list[DocumentChunk]) -> int:
        unique_chunks: dict[str, DocumentChunk] = {}
        for chunk in chunks:
            if chunk.chunk_id and chunk.text.strip():
                unique_chunks[chunk.chunk_id] = chunk

        self._chunks = unique_chunks
        self._term_counts = {}
        self._document_lengths = {}
        self._document_frequencies = Counter()

        for chunk_id, chunk in unique_chunks.items():
            terms = tokenize(chunk.text)
            counts = Counter(terms)
            self._term_counts[chunk_id] = counts
            self._document_lengths[chunk_id] = len(terms)
            self._document_frequencies.update(counts.keys())

        self.document_count = len(unique_chunks)
        if self.document_count:
            self._average_document_length = (
                sum(self._document_lengths.values()) / self.document_count
            )
        else:
            self._average_document_length = 0.0

        self._idf = {
            term: math.log(
                1.0
                + (
                    (self.document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
            )
            for term, document_frequency in self._document_frequencies.items()
        }
        return self.document_count

    def refresh(self, chunks: list[DocumentChunk]) -> int:
        return self.build_index(chunks)

    def clear(self) -> None:
        self.build_index([])

    def active_chunks(self) -> list[DocumentChunk]:
        return list(self._chunks.values())

    def synchronize_if_changed(self, chunks: list[DocumentChunk]) -> bool:
        incoming = {
            chunk.chunk_id: chunk
            for chunk in chunks
            if chunk.chunk_id and chunk.text.strip()
        }
        active_ids = set(self._chunks)
        if active_ids == set(incoming):
            changed = any(
                self._chunks[chunk_id].text != chunk.text
                or self._chunks[chunk_id].document_id != chunk.document_id
                or self._chunks[chunk_id].document_name != chunk.document_name
                for chunk_id, chunk in incoming.items()
            )
            if not changed:
                return False
        self.build_index(list(incoming.values()))
        return True

    def score_document(self, query_terms: list[str], chunk_id: str) -> float:
        counts = self._term_counts.get(chunk_id)
        if counts is None or not query_terms or self.document_count == 0:
            return 0.0

        document_length = self._document_lengths[chunk_id]
        if self._average_document_length == 0:
            return 0.0

        score = 0.0
        for term in set(query_terms):
            frequency = counts.get(term, 0)
            if frequency == 0:
                continue
            idf = self.calculate_idf(term)
            denominator = frequency + self.k1 * (
                1.0
                - self.b
                + self.b * document_length / self._average_document_length
            )
            score += idf * (
                frequency * (self.k1 + 1.0) / denominator
            )
        return score

    def search(
        self,
        query: str,
        top_k: int = 20,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if top_k > 100:
            raise ValueError("top_k must not exceed 100.")

        started = time.perf_counter()
        query_terms = tokenize(query)
        if not query_terms or self.document_count == 0:
            self.last_search_latency = time.perf_counter() - started
            return []

        selected_ids = list(
            dict.fromkeys(
                document_ids
                or ([] if document_id is None else [document_id])
            )
        )
        selected_set = set(selected_ids)
        scored: list[tuple[str, float]] = []

        for chunk_id, chunk in self._chunks.items():
            if selected_set and chunk.document_id not in selected_set:
                continue
            score = self.score_document(query_terms, chunk_id)
            if score > 0 and math.isfinite(score):
                scored.append((chunk_id, score))

        scored.sort(
            key=lambda item: (
                -item[1],
                item[1] == 0,
                self._chunks[item[0]].chunk_id,
            )
        )
        self.last_search_latency = time.perf_counter() - started

        return [
            RetrievalResult(chunk=self._chunks[chunk_id], score=score)
            for chunk_id, score in scored[:top_k]
        ]

    def index_status(self) -> dict[str, object]:
        return {
            "bm25_indexed_chunk_count": self.document_count,
            "bm25_k1": self.k1,
            "bm25_b": self.b,
            "bm25_average_document_length": round(
                self._average_document_length,
                4,
            ),
        }
