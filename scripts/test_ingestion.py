import json
import sys
import time
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.ingestion.chunker import (
    fixed_size_chunk,
    recursive_chunk,
)


CONFIGURATIONS = [
    (128, 25),
    (256, 50),
    (512, 100),
    (1024, 200),
]


def summarize(chunks: list[object], elapsed: float) -> dict[str, object]:
    character_lengths = [chunk.character_count for chunk in chunks]
    token_lengths = [chunk.token_count for chunk in chunks]
    sentence_endings = sum(chunk.text.rstrip().endswith((".", "!", "?")) for chunk in chunks)
    paragraph_starts = sum(chunk.text.startswith("\n\n") or not chunk.text.startswith("\n") for chunk in chunks)
    return {
        "total_chunks": len(chunks),
        "average_chunk_characters": sum(character_lengths) / len(character_lengths) if character_lengths else 0,
        "minimum_chunk_characters": min(character_lengths) if character_lengths else 0,
        "maximum_chunk_characters": max(character_lengths) if character_lengths else 0,
        "average_chunk_tokens": sum(token_lengths) / len(token_lengths) if token_lengths else 0,
        "minimum_chunk_tokens": min(token_lengths) if token_lengths else 0,
        "maximum_chunk_tokens": max(token_lengths) if token_lengths else 0,
        "processing_time_seconds": elapsed,
        "chunks_with_sentence_boundary_end": sentence_endings,
        "chunks_with_paragraph_boundary_start": paragraph_starts,
    }


def main() -> None:
    sample_path = Path("data/samples/sample.txt")
    text = sample_path.read_text(encoding="utf-8")
    results: dict[str, object] = {
        "sample_document": str(sample_path),
        "sample_word_count": len(text.split()),
        "sample_character_count": len(text),
        "measurement_unit": "identical chunk_size and chunk_overlap token counts",
        "configurations": {},
    }

    configuration_results: dict[str, object] = {}
    for chunk_size, overlap in CONFIGURATIONS:
        started = time.perf_counter()
        fixed = fixed_size_chunk(
            text,
            chunk_size,
            overlap,
            "experiment-fixed",
            sample_path.name,
        )
        fixed_elapsed = time.perf_counter() - started

        started = time.perf_counter()
        recursive = recursive_chunk(
            text,
            chunk_size,
            overlap,
            "experiment-recursive",
            sample_path.name,
        )
        recursive_elapsed = time.perf_counter() - started

        configuration_results[f"{chunk_size}-{overlap}"] = {
            "fixed_size": summarize(fixed, fixed_elapsed),
            "recursive": summarize(recursive, recursive_elapsed),
        }

    results["configurations"] = configuration_results
    output_path = Path("data/processed/chunking_experiment.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = Path("data/processed/chunking_experiment.csv")
    csv_rows: list[dict[str, object]] = []
    for configuration, strategies in configuration_results.items():
        for strategy, summary in strategies.items():
            csv_rows.append({
                "configuration": configuration,
                "strategy": strategy,
                **summary,
            })
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(json.dumps(results, indent=2))
    print(f"Results saved to {output_path}")
    print(f"CSV results saved to {csv_path}")


if __name__ == "__main__":
    main()
