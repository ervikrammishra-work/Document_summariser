from backend.app.schemas.chat import SourceCitation
from backend.app.services.generation.context_builder import ContextBuildResult


def validate_citations(
    source_ids: list[str],
    context: ContextBuildResult,
    selected_document_ids: list[str] | None = None,
) -> tuple[list[SourceCitation], list[str]]:
    citations: list[SourceCitation] = []
    invalid: list[str] = []
    seen: set[str] = set()

    for source_id in source_ids:
        if source_id in seen:
            continue
        seen.add(source_id)
        result = context.source_map.get(source_id)
        if result is None:
            invalid.append(source_id)
            continue
        chunk = result.chunk
        if selected_document_ids is not None and chunk.document_id not in selected_document_ids:
            invalid.append(source_id)
            continue
        citations.append(
            SourceCitation(
                source_id=source_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                excerpt=chunk.text,
                retrieval_score=float(result.score),
            )
        )
    return citations, invalid
