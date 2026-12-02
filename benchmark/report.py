"""Score the runs against the answer key and compare them side by side.

Run: uv run python -m benchmark.report [--check]
Reads results_baseline.json + results_guarded.json (+ results_raw.json if it
exists), prints the table and writes benchmark/report.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT = BENCHMARK_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.run_utils import load_prompts  # noqa: E402
from benchmark.scorer import score_run  # noqa: E402

RUNS = {
    "raw": BENCHMARK_DIR / "results_raw.json",  # optional
    "baseline": BENCHMARK_DIR / "results_baseline.json",
    "guarded": BENCHMARK_DIR / "results_guarded.json",
}
OPTIONAL_RUNS = {"raw"}
REPORT_PATH = BENCHMARK_DIR / "report.md"

METRICS = [
    ("valid_json_pct", "Valid JSON %", True),
    ("schema_valid_pct", "Schema valid %", True),
    ("field_accuracy_pct", "Field accuracy %", True),
    ("exact_match_pct", "Exact match (all 5 fields) %", True),
    ("hallucination_pct", "Hallucination % (null fields filled, usable outputs only)", False),
    ("invalid_outputs", "Unusable outputs (count)", False),
    ("guard_failed", "  of which guard_failed", False),
    ("correct_refusal_pct", "Correct refusal %", True),
    ("latency_p50_ms", "Latency p50 (ms)", False),
    ("latency_p95_ms", "Latency p95 (ms)", False),
]


def _fmt(value) -> str:
    return "–" if value is None else f"{value:g}"


def _delta(base, guard, higher_is_better: bool) -> str:
    if base is None or guard is None:
        return "–"
    diff = round(guard - base, 1)
    if diff == 0:
        return "0"
    better = (diff > 0) == higher_is_better
    return f"{diff:+g} {'✅' if better else '❌'}"


def _effects(scores: dict) -> list[tuple[str, str, str]]:
    """(label, from run, to run) columns. With raw: prompt effect + guard effect."""
    if "raw" in scores:
        return [("Prompt effect", "raw", "baseline"), ("Guard effect", "baseline", "guarded")]
    return [("Change", "baseline", "guarded")]


def overall_table(scores: dict[str, dict], metrics=METRICS) -> list[str]:
    """Markdown rows: one per metric, a column per run, then the effect columns."""
    names = [n for n in RUNS if n in scores]  # raw (if present), baseline, guarded
    effects = _effects(scores)
    titles = [n.capitalize() for n in names] + [label for label, _, _ in effects]
    lines = ["| " + " | ".join(["Metric", *titles]) + " |", "|" + " --- |" * (len(titles) + 1)]
    for key, label, higher in metrics:
        vals = [scores[n]["overall"][key] for n in names]
        deltas = [_delta(scores[a]["overall"][key], scores[b]["overall"][key], higher) for _, a, b in effects]
        lines.append("| " + " | ".join([label, *map(_fmt, vals), *deltas]) + " |")
    return lines


def build_report(scores: dict[str, dict], metas: dict[str, dict]) -> str:
    names = [n for n in RUNS if n in scores]  # raw (if present), baseline, guarded
    effects = _effects(scores)
    titles = [n.capitalize() for n in names] + [label for label, _, _ in effects]

    lines = ["# Benchmark report", ""]
    for name in names:
        m = metas[name]
        lines.append(
            f"- **{name}**: model `{m.get('model')}`, temperature {m.get('temperature')}, "
            f"system prompt `{m.get('system_prompt_sha')}`, run {m.get('run_at')}, "
            f"{m.get('total')} prompts ({m.get('cached', 0)} from cache, "
            f"{m.get('llm_call_failed', 0)} LLM call failures, "
            f"fallback used: {m.get('fallback_used', 0)})"
        )
    for name in names:
        o = scores[name]["overall"]
        lines.append(
            f"- **{name} scored: {o['scored']}/{o['prompts']}** "
            f"({o['llm_call_failed']} failed calls left out of every metric)"
        )
    if "raw" in scores:
        lines.append("- Prompt effect = baseline - raw (rules prompt); guard effect = guarded - baseline (Guardrails).")

    lines += ["", "## Overall", "", *overall_table(scores)]

    lines += ["", "## Field outcomes", "", "| " + " | ".join(["Outcome", *[n.capitalize() for n in names]]) + " |",
              "|" + " --- |" * (len(names) + 1)]
    for outcome in scores["baseline"]["overall"]["outcomes"]:
        counts = [str(scores[n]["overall"]["outcomes"][outcome]) for n in names]
        lines.append("| " + " | ".join([outcome, *counts]) + " |")

    lines += ["", "## By failure type (exact match %)", "",
              "| " + " | ".join(["Failure type", "Prompts", *titles]) + " |", "|" + " --- |" * (len(titles) + 2)]
    for ftype, b_sub in scores["baseline"]["by_expected_failure"].items():
        def em(name):
            return scores[name]["by_expected_failure"].get(ftype, {}).get("exact_match_pct")
        vals = [_fmt(em(n)) for n in names]
        deltas = [_delta(em(a), em(b), True) for _, a, b in effects]
        lines.append("| " + " | ".join([ftype, str(b_sub["prompts"]), *vals, *deltas]) + " |")
    return "\n".join(lines) + "\n"


def load_scores() -> tuple[dict[str, dict], dict[str, dict]]:
    """Score every saved results file. Exits if a required one is missing."""
    prompts = load_prompts()
    scores, metas = {}, {}
    for name, path in RUNS.items():
        if not path.exists():
            if name in OPTIONAL_RUNS:
                continue
            sys.exit(f"{path.name} not found. Run: uv run python -m benchmark.{name}_runner")
        with path.open(encoding="utf-8") as f:
            payload = json.load(f)
        metas[name] = payload.get("meta", {})
        scores[name] = score_run(payload["results"], prompts)
    return scores, metas


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="exit 1 if report.md is out of date; write nothing")
    args = parser.parse_args(argv if argv is not None else [])

    report = build_report(*load_scores())
    if args.check:
        current = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
        if current != report:
            sys.exit(f"{REPORT_PATH.name} is out of date. Run: uv run python -m benchmark.report")
        print(f"{REPORT_PATH.name} is up to date.")
        return report
    REPORT_PATH.write_text(report, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print(report)
    print(f"Wrote {REPORT_PATH}")
    return report


if __name__ == "__main__":
    main(sys.argv[1:])
