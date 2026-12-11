from sentence_transformers import SentenceTransformer


class EmbeddingModelError(ValueError):
    """Raised when an embedding model or generated embedding is invalid."""


class LocalEmbeddingModel:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
    ) -> None:
        if device != "cpu":
            raise EmbeddingModelError("Day 2 embedding generation is CPU-only.")
        self.model_name = model_name
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)
        self.dimension = int(self._model.get_embedding_dimension())

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        normalize: bool = True,
    ):
        if not texts:
            raise EmbeddingModelError("Cannot generate embeddings for empty text.")
        if batch_size <= 0:
            raise EmbeddingModelError("Embedding batch size must be greater than zero.")

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return embeddings
