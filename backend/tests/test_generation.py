import json

from backend.app.schemas.document import DocumentChunk
from backend.app.schemas.generation import GenerationResult, StructuredRAGAnswer, RAGAnswerStatus
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.generation.context_builder import build_context
from backend.app.services.generation.citation_validator import validate_citations
from backend.app.services.generation.metrics import exact_match, token_f1
from backend.app.services.generation.query_rewriter import rewrite_query
from backend.app.services.generation.llm_client import ChatHistoryItem


def make_result(chunk_id: str = "chunk-1", document_id: str = "doc-1", text: str = "A primary key identifies a record.") -> RetrievalResult:
    return RetrievalResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            document_name="database.pdf",
            page_number=4,
            chunk_index=0,
            text=text,
            character_count=len(text),
            token_count=10,
            chunking_strategy="embedding_recursive",
            tokenizer_name="sentence-transformers/all-MiniLM-L6-v2",
            content_token_count=10,
            sequence_token_count=12,
        ),
        score=0.91,
    )


def test_context_builder_assigns_and_maps_source_ids() -> None:
    context = build_context([make_result(), make_result("chunk-2", text="A foreign key references a primary key.")], 3000)
    assert context.source_ids == ["S1", "S2"]
    assert context.source_map["S1"].chunk.chunk_id == "chunk-1"
    assert "SOURCE: [S1]" in context.text
    assert "PAGE: 4" in context.text
    assert context.excluded == []


def test_context_builder_removes_exact_duplicates() -> None:
    context = build_context([make_result(), make_result("chunk-2")], 3000)
    assert context.source_ids == ["S1"]
    assert context.excluded == ["chunk-2"]


def test_context_builder_respects_budget_and_handles_empty() -> None:
    context = build_context([], 3000)
    assert context.text == "NO_DOCUMENT_EVIDENCE"
    assert context.source_ids == []
    empty_budget = build_context([make_result(text="word " * 500)], 600)
    assert len(empty_budget.included) == 0


def test_citation_validator_rejects_fabricated_ids() -> None:
    context = build_context([make_result()], 3000)
    citations, invalid = validate_citations(["S1", "S999"], context)
    assert [item.source_id for item in citations] == ["S1"]
    assert invalid == ["S999"]
    assert citations[0].excerpt == "A primary key identifies a record."


def test_structured_answer_schema_parses() -> None:
    value = StructuredRAGAnswer.model_validate(
        {"answer": "It is a unique identifier.", "status": "answered", "source_ids": ["S1"]}
    )
    assert value.status == RAGAnswerStatus.answered


class FakeRewriteLLM:
    def generate(self, **kwargs):
        from backend.app.schemas.generation import GenerationResult

        return GenerationResult(
            content="Can a primary key contain duplicate values?",
            model="fake",
            generation_latency=0.01,
        )


def test_contextual_query_rewriter_uses_history() -> None:
    history = [
        ChatHistoryItem(role="user", content="What is a primary key?"),
        ChatHistoryItem(role="assistant", content="It uniquely identifies a record."),
    ]
    rewritten = rewrite_query(
        "Can it contain duplicate values?",
        history,
        llm=FakeRewriteLLM(),
    )
    assert "primary key" in rewritten.lower()
    assert "duplicate" in rewritten.lower()


def test_generation_metrics() -> None:
    assert exact_match("Primary key.", "primary key") == 1.0
    assert token_f1("a primary key", "a primary key") == 1.0
    assert token_f1("cat", "dog") == 0.0
