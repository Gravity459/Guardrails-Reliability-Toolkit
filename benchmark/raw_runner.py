"""Raw: same model, only a one-line JSON instruction. No rules prompt, no Guardrails.

Shows what the model does on its own, so the report can split the gains into
"prompt effect" (raw -> baseline) and "guard effect" (baseline -> guarded).

Run: uv run python -m benchmark.raw_runner [--refresh]
Saves raw outputs to results_raw.json; score them with benchmark.report.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT = BENCHMARK_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.llm_client import call_with_fallback  # noqa: E402
from app.prompts import RAW_INSTRUCTION, build_raw_messages  # noqa: E402
from benchmark.run_utils import TEMPERATURE, run_benchmark  # noqa: E402

RESULTS_PATH = BENCHMARK_DIR / "results_raw.json"
MODEL = os.getenv("LLM_PRIMARY_MODEL")


def call(prompt: str) -> dict:
    result = call_with_fallback(build_raw_messages(prompt), MODEL, temperature=TEMPERATURE)
    return {
        "raw_output": result["text"],
        "error": None,
        "model_used": result["model_used"],
        "fallback_reason": result["fallback_reason"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and call Gemini again")
    args = parser.parse_args(argv)
    run_benchmark("raw", call, MODEL, RESULTS_PATH, refresh=args.refresh, system=RAW_INSTRUCTION)


if __name__ == "__main__":
    main()
