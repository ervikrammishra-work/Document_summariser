import math

from backend.app.schemas.retrieval import FusedRetrievalResult, RetrievalResult


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalResult]],
    k: int = 60,
) -> list[FusedRetrievalResult]:
    if k < 0:
        raise ValueError("RRF k must be non-negative.")

    if not ranked_lists:
        return []

    fused: dict[str, dict[str, object]] = {}

    for list_index, ranked_results in enumerate(ranked_lists):
        rank_field = "dense" if list_index == 0 else "sparse" if list_index == 1 else f"ranked_{list_index}"
        seen_in_list: set[str] = set()
        rank = 0
        for item in ranked_results:
            chunk_id = item.chunk.chunk_id
            if chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk_id)
            rank += 1
            entry = fused.setdefault(
                chunk_id,
                {
                    "chunk": item.chunk,
                    "score": 0.0,
                },
            )
            entry["score"] = float(entry["score"]) + 1.0 / (k + rank)

            rank_key = f"{rank_field}_rank"
            score_key = f"{rank_field}_score"
            existing_rank = entry.get(rank_key)
            if existing_rank is None or rank < int(existing_rank):
                entry[rank_key] = rank
                entry[score_key] = item.score

    candidates = list(fused.values())
    candidates.sort(
        key=lambda entry: (
            -float(entry["score"]),
            str(entry["chunk"].chunk_id),
        )
    )

    results: list[FusedRetrievalResult] = []
    for entry in candidates:
        fused_score = float(entry["score"])
        if not math.isfinite(fused_score):
            raise ValueError("RRF produced a non-finite score.")
        results.append(
            FusedRetrievalResult(
                chunk=entry["chunk"],
                fused_score=fused_score,
                dense_rank=entry.get("dense_rank"),
                sparse_rank=entry.get("sparse_rank"),
                dense_score=entry.get("dense_score"),
                sparse_score=entry.get("sparse_score"),
            )
        )
    return results
