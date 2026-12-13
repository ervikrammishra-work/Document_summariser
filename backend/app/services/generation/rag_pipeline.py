import json
import time

from pydantic import BaseModel

from backend.app.config import settings
from backend.app.prompts.rag import RAG_SYSTEM_PROMPT
from backend.app.schemas.chat import ChatHistoryMessage, SourceCitation
from backend.app.schemas.generation import RAGAnswerStatus, StructuredRAGAnswer, TokenUsage
from backend.app.schemas.retrieval import RetrievalResult
from backend.app.services.conversation.history import to_llm_history
from backend.app.services.generation.citation_validator import validate_citations
from backend.app.services.generation.context_builder import build_context
from backend.app.services.generation.llm_client import GroqLLMClient
from backend.app.services.generation.query_rewriter import rewrite_query
from backend.app.services.retrieval.semantic import SemanticSearch


class RAGResponse(BaseModel):
    question: str
    answer: str
    status: RAGAnswerStatus
    pipeline_name: str = "basic_rag"
    model: str
    retrieved_evidence: list[RetrievalResult]
    validated_citations: list[SourceCitation]
    retrieval_scores: list[float]
    token_usage: TokenUsage
    query_embedding_latency: float
    retrieval_latency: float
    context_construction_latency: float
    generation_latency: float
    total_latency: float
    validation_failed: bool = False


class RAGPipeline:
    def __init__(
        self,
        semantic_search: SemanticSearch,
        llm: GroqLLMClient | None = None,
    ) -> None:
        self.semantic_search = semantic_search
        self.llm = llm or GroqLLMClient()

    def answer(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
        history: list[ChatHistoryMessage] | None = None,
    ) -> RAGResponse:
        started = time.perf_counter()
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        if len(question) > 4000:
            raise ValueError("Question exceeds 4000 characters.")

        llm_history = to_llm_history(history or [])
        search_question = rewrite_query(question, llm_history, self.llm)

        retrieval_started = time.perf_counter()
        retrieved = self.semantic_search.search(
            query=search_question,
            top_k=top_k or settings.rag_top_k,
            document_ids=document_ids,
            score_threshold=score_threshold,
        )
        retrieval_latency = time.perf_counter() - retrieval_started
        # Embedding is performed inside SemanticSearch; report that stage's duration separately.
        embedding_latency = self.semantic_search.last_query_embedding_latency
        retrieval_latency = self.semantic_search.last_retrieval_latency

        if not retrieved:
            context_started = time.perf_counter()
            context = build_context(retrieved, settings.rag_context_token_budget)
            context_latency = time.perf_counter() - context_started
            return RAGResponse(
                question=question,
                answer="The answer could not be found in the selected documents.",
                status=RAGAnswerStatus.insufficient_evidence,
                model=self.llm.model,
                retrieved_evidence=[],
                validated_citations=[],
                retrieval_scores=[],
                token_usage=TokenUsage(),
                query_embedding_latency=embedding_latency,
                retrieval_latency=retrieval_latency,
                context_construction_latency=context_latency,
                generation_latency=0.0,
                total_latency=time.perf_counter() - started,
            )

        context_started = time.perf_counter()
        context = build_context(retrieved, settings.rag_context_token_budget)
        context_latency = time.perf_counter() - context_started

        user_message = (
            f"QUESTION:\n{question}\n\n"
            "DOCUMENT EVIDENCE:\n"
            f"{context.text}\n\n"
            "Return JSON matching the required schema."
        )
        result = self.llm.generate(
            system_instructions=RAG_SYSTEM_PROMPT,
            user_message=user_message,
            history=llm_history,
            structured_schema=StructuredRAGAnswer,
            schema_name="rag_answer",
        )
        parsed = StructuredRAGAnswer.model_validate(json.loads(result.content))

        citations, invalid = validate_citations(
            parsed.source_ids,
            context,
            selected_document_ids=document_ids,
        )
        validation_failed = bool(invalid)
        if invalid:
            repair_message = (
                f"{user_message}\n\n"
                f"Citation repair required. These source IDs are invalid: {', '.join(invalid)}. "
                "Remove unsupported citations and cite only source IDs present in DOCUMENT EVIDENCE."
            )
            repaired = self.llm.generate(
                system_instructions=RAG_SYSTEM_PROMPT,
                user_message=repair_message,
                history=llm_history,
                structured_schema=StructuredRAGAnswer,
                schema_name="rag_answer_repair",
            )
            repaired_answer = StructuredRAGAnswer.model_validate(json.loads(repaired.content))
            repaired_citations, repaired_invalid = validate_citations(
                repaired_answer.source_ids,
                context,
                selected_document_ids=document_ids,
            )
            if repaired_invalid:
                return RAGResponse(
                    question=question,
                    answer="Citation validation failed; refusing to present an unsupported answer.",
                    status=RAGAnswerStatus.insufficient_evidence,
                    model=repaired.model,
                    retrieved_evidence=retrieved,
                    validated_citations=repaired_citations,
                    retrieval_scores=[item.score for item in retrieved],
                    token_usage=TokenUsage(
                        prompt_tokens=repaired.prompt_tokens,
                        completion_tokens=repaired.completion_tokens,
                        total_tokens=repaired.total_tokens,
                    ),
                    query_embedding_latency=embedding_latency,
                    retrieval_latency=retrieval_latency,
                    context_construction_latency=context_latency,
                    generation_latency=repaired.generation_latency,
                    total_latency=time.perf_counter() - started,
                    validation_failed=True,
                )
            parsed = repaired_answer
            citations = repaired_citations
            result = repaired
            validation_failed = False

        return RAGResponse(
            question=question,
            answer=parsed.answer,
            status=parsed.status,
            model=result.model,
            retrieved_evidence=retrieved,
            validated_citations=citations,
            retrieval_scores=[item.score for item in retrieved],
            token_usage=TokenUsage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
            ),
            query_embedding_latency=embedding_latency,
            retrieval_latency=retrieval_latency,
            context_construction_latency=context_latency,
            generation_latency=result.generation_latency,
            total_latency=time.perf_counter() - started,
            validation_failed=validation_failed,
        )
