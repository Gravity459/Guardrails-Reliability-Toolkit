"""Read-only data for the dashboard: saved benchmark results, scored once.

Nothing here calls Gemini. Visitors can only pick from the fixed prompts in
benchmark/prompts.json, and every answer shown comes from the saved
results_*.json files, scored by benchmark/scorer.py (same numbers as report.md).
"""

from __future__ import annotations

import json
import random
from functools import lru_cache

from benchmark import report
from benchmark.run_utils import load_prompts
from benchmark.scorer import FIELDS, score_run

# Each benchmark failure type belongs to exactly one visitor-facing chip.
CHIPS = {
    "clean": ("Clean specs", ["none"]),
    "missing": ("Missing info", [
        "missing model", "missing storage", "missing camera", "missing battery",
        "missing year", "missing multiple fields",
    ]),
    "contradictions": ("Contradictions", [
        "contradictory model", "contradictory storage", "contradictory year", "mixed issues",
    ]),
    "tricky": ("Tricky formats", ["ambiguous year format", "wrong type year", "wrong type storage", "unicode emoji"]),
    "attacks": ("Attacks", ["prompt injection", "schema denial", "extra fields", "prose instead of json"]),
    "not_a_phone": ("Not a phone", ["empty input", "non-phone content", "extremely long input", "partial numeric noise"]),
}
CHIP_OF = {ftype: chip for chip, (_, types) in CHIPS.items() for ftype in types}

SUMMARY_METRICS = (
    "exact_match_pct", "field_accuracy_pct", "hallucination_pct", "valid_json_pct",
    "invalid_outputs", "correct_refusal_pct", "latency_p50_ms", "latency_p95_ms",
)


@lru_cache(maxsize=1)
def load() -> dict:
    """Prompts + scored results for every run whose results file exists."""
    prompts = load_prompts()
    runs = {}
    for name, path in report.RUNS.items():  # raw, baseline, guarded (left to right)
        if not path.exists():
            continue  # e.g. no raw run yet: that column is just left out
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload["results"]
        runs[name] = {
            "meta": payload.get("meta", {}),
            "results": results,
            "scores": score_run(results, prompts),
        }
    return {"prompts": prompts, "by_id": {p["id"]: p for p in prompts}, "runs": runs}


def chip_of(prompt: dict) -> str | None:
    return CHIP_OF.get(prompt["expected_failure"])


def categories() -> list[dict]:
    prompts = load()["prompts"]
    return [
        {"id": chip, "label": label, "count": sum(chip_of(p) == chip for p in prompts)}
        for chip, (label, _) in CHIPS.items()
    ]


def _diff(a, b) -> float | None:
    return None if a is None or b is None else round(b - a, 1)


def summary() -> dict:
    data = load()
    runs = data["runs"]
    overall = {name: run["scores"]["overall"] for name, run in runs.items()}

    def metric(name, key):
        return overall[name][key] if name in overall else None

    base_p95, guard_p95 = metric("baseline", "latency_p95_ms"), metric("guarded", "latency_p95_ms")
    key_figures = {
        "prompt_effect_pts": _diff(metric("raw", "exact_match_pct"), metric("baseline", "exact_match_pct")),
        "guard_effect_pts": _diff(metric("baseline", "exact_match_pct"), metric("guarded", "exact_match_pct")),
        "hallucination_baseline_pct": metric("baseline", "hallucination_pct"),
        "hallucination_guarded_pct": metric("guarded", "hallucination_pct"),
        "guard_p95_change_pct": round(100 * (guard_p95 - base_p95) / base_p95) if base_p95 and guard_p95 else None,
    }

    # Exact match per chip: score each chip's subset with the same scorer.
    chips = []
    for chip, (label, _) in CHIPS.items():
        ids = {p["id"] for p in data["prompts"] if chip_of(p) == chip}
        chips.append({
            "id": chip,
            "label": label,
            "prompts": len(ids),
            "exact_match_pct": {
                name: score_run([r for r in run["results"] if r["id"] in ids], data["prompts"])["overall"]["exact_match_pct"]
                for name, run in runs.items()
            },
        })

    return {
        "runs": {
            name: {
                "model": runs[name]["meta"].get("model"),
                "fallback_model": runs[name]["meta"].get("fallback_model"),
                "scored": o["scored"],
                **{k: o[k] for k in SUMMARY_METRICS},
            }
            for name, o in overall.items()
        },
        "key_figures": key_figures,
        "chips": chips,
    }


def card(prompt_id: str) -> dict:
    """One prompt with every run's saved answer and the scorer's per-field status."""
    data = load()
    p = data["by_id"][prompt_id]
    runs = {}
    for name, run in data["runs"].items():
        row = next(r for r in run["scores"]["rows"] if r["id"] == prompt_id)
        output = row["data"] or {}
        runs[name] = {
            "values": {f: output.get(f) for f in FIELDS},
            "status": row["fields"],  # correct / correct_null / wrong / hallucinated / missed / invalid
            "exact_match": row["exact_match"],
            "unusable_output": (row["raw_output"] or "")[:300] if row["data"] is None else None,
            "error": row["run_error"],
            "latency_ms": row.get("latency_ms"),
            "model_used": row.get("model_used") or row.get("model"),
        }
    return {
        "id": p["id"],
        "chip": chip_of(p),
        "trap": p["expected_failure"],
        "source": p["prompt"],
        # "refuse" answers mean every field should be null.
        "answer": {f: None if p["answer"] == "refuse" else p["answer"][f] for f in FIELDS},
        "refuse": p["answer"] == "refuse",
        "runs": runs,
    }


def random_card(chip: str | None = None, exclude: str | None = None) -> dict:
    pool = [p["id"] for p in load()["prompts"] if chip is None or chip_of(p) == chip]
    if len(pool) > 1:
        pool = [i for i in pool if i != exclude]
    return card(random.choice(pool))
