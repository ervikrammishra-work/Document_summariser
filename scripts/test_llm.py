"""Live Groq smoke test. Run only when GROQ_API_KEY is configured."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.generation.llm_client import GroqLLMClient
from backend.app.schemas.generation import StructuredRAGAnswer


if __name__ == "__main__":
    llm = GroqLLMClient()
    result = llm.generate(
        system_instructions="Return a structured answer about the sample topic.",
        user_message="Respond that the smoke test succeeded.",
        structured_schema=StructuredRAGAnswer,
        schema_name="llm_smoke_test",
    )
    print(result.model_dump_json(indent=2))
