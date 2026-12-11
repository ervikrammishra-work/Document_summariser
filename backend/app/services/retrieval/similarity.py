import numpy as np


def precision_at(ranked_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    retrieved = ranked_ids[:k]
    if not retrieved:
        return 0.0
    relevant = set(relevant_ids)
    return len([chunk_id for chunk_id in retrieved if chunk_id in relevant]) / len(retrieved)


def recall_at(ranked_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return len(retrieved.intersection(relevant)) / len(relevant)


def hit_rate_at(ranked_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    relevant = set(relevant_ids)
    return 1.0 if relevant.intersection(ranked_ids[:k]) else 0.0


def reciprocal_rank(ranked_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    if vector_a.shape != vector_b.shape:
        raise ValueError("Cosine similarity vectors must have identical shapes.")
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Cosine similarity is undefined for zero vectors.")
    return float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
