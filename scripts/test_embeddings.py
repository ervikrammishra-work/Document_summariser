import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.embeddings.model import LocalEmbeddingModel


def main() -> None:
    model = LocalEmbeddingModel(device="cpu")
    texts = [
        "PDF text extraction preserves page numbers.",
        "Qdrant stores persistent vector embeddings.",
        "Semantic retrieval ranks document chunks.",
    ]
    embeddings = model.encode(texts, batch_size=3, normalize=True)

    result = {
        "model_name": model.model_name,
        "device": model.device,
        "embedding_count": len(texts),
        "embedding_dimension": model.dimension,
        "vector_shape": list(embeddings.shape),
        "normalized": True,
    }
    output = PROJECT_ROOT / "results" / "day2" / "embedding_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
