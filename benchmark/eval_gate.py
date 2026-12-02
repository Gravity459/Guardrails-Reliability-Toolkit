"""CI quality gate on the saved results (no API key, no live calls).

Run: uv run python -m benchmark.eval_gate
Exits 1 if baseline or guarded falls below a threshold. Raw is not gated:
it is the "no rules prompt" reference and is expected to score low.
"""

from __future__ import annotations

import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT = BENCHMARK_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import report  # noqa: E402

GATED_RUNS = ("baseline", "guarded")
# metric: (comparison, limit)
THRESHOLDS = {
    "exact_match_pct": (">=", 90.0),
    "hallucination_pct": ("<=", 3.0),
    "valid_json_pct": ("==", 100.0),
}
_OK = {">=": lambda v, t: v >= t, "<=": lambda v, t: v <= t, "==": lambda v, t: v == t}


def check(scores: dict[str, dict]) -> list[str]:
    """One message per failed threshold (empty list = gate passes)."""
    failures = []
    for run in GATED_RUNS:
        overall = scores[run]["overall"]
        for metric, (op, limit) in THRESHOLDS.items():
            value = overall[metric]
            if value is None or not _OK[op](value, limit):
                failures.append(f"{run} {metric} = {value} (needs {op} {limit:g})")
    return failures


def main() -> None:
    scores, _ = report.load_scores()
    failures = check(scores)
    for run in GATED_RUNS:
        o = scores[run]["overall"]
        print(f"{run}: " + ", ".join(f"{m}={o[m]}" for m in THRESHOLDS))
    if failures:
        sys.exit("Eval gate FAILED:\n  " + "\n  ".join(failures))
    print("Eval gate passed.")


if __name__ == "__main__":
    main()
