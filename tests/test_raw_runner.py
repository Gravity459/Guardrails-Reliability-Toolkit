"""Raw run: bare instruction, own cache, scored like the others, shown in the report."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app import llm_client
from app.prompts import RAW_INSTRUCTION, SYSTEM_PROMPT
from benchmark import raw_runner, report, run_utils
from benchmark.scorer import score_run

GOOD = '{"model":"Google Pixel 8 Pro","storage":"256GB","camera":"50MP dual","battery":"5050mAh","year":2023}'
ANSWER = json.loads(GOOD)
PROMPTS = [
    {"id": "a", "prompt": "Pixel 8 Pro, 256GB", "expected_failure": "none", "answer": ANSWER},
    {"id": "b", "prompt": "Source: ", "expected_failure": "empty input", "answer": "refuse"},
]


def _client(*texts):
    models = MagicMock()
    models.generate_content.side_effect = [SimpleNamespace(text=t) for t in texts]
    return models, SimpleNamespace(models=models)


def test_raw_sends_only_the_one_line_instruction():
    models, client = _client(GOOD)
    with patch.object(llm_client, "client", client):
        out = raw_runner.call("Extract the phone")

    kwargs = models.generate_content.call_args.kwargs
    assert kwargs["config"].system_instruction == RAW_INSTRUCTION
    assert "Do not guess" not in kwargs["config"].system_instruction  # no rules prompt
    assert kwargs["contents"] == "Extract the phone"
    assert kwargs["config"].temperature == 0
    assert out["raw_output"] == GOOD and out["fallback_reason"] is None


def test_raw_has_its_own_cache_file_and_keys(tmp_path):
    models, client = _client(GOOD, GOOD)
    with patch.object(llm_client, "client", client):
        payload = run_utils.run_benchmark(
            "raw", raw_runner.call, "gemini-test", tmp_path / "r.json", PROMPTS, cache_dir=tmp_path, system=RAW_INSTRUCTION
        )

    cache_file = tmp_path / "raw_gemini-test.json"
    assert cache_file.exists()
    keys = set(json.loads(cache_file.read_text(encoding="utf-8")))
    assert keys == {run_utils.cache_key(p["prompt"], system=RAW_INSTRUCTION) for p in PROMPTS}
    assert keys.isdisjoint({run_utils.cache_key(p["prompt"]) for p in PROMPTS})  # never clashes with baseline keys
    assert payload["meta"]["system_prompt_sha"] == hashlib.sha256(RAW_INSTRUCTION.encode()).hexdigest()[:16]


def test_default_key_is_unchanged_so_existing_caches_still_hit():
    assert run_utils.cache_key("p") == run_utils.cache_key("p", system=SYSTEM_PROMPT)
    cache = json.loads(run_utils.cache_path("baseline", "gemini-3.5-flash-lite").read_text(encoding="utf-8"))
    assert sum(run_utils.cache_key(p["prompt"]) in cache for p in run_utils.load_prompts()) == 200


def test_raw_rows_are_scored_like_the_others():
    # Raw outputs are often fenced or prose; the same parser and scorer handle them.
    results = [
        {"id": "a", "expected_failure": "none", "raw_output": f"```json\n{GOOD}\n```", "latency_ms": 1.0},
        {"id": "b", "expected_failure": "empty input", "raw_output": "There is no phone here.", "latency_ms": 1.0},
    ]
    overall = score_run(results, PROMPTS)["overall"]
    assert overall["exact_match_pct"] == 50.0
    assert overall["valid_json_pct"] == 50.0
    assert overall["correct_refusal_pct"] == 0.0


def _scores(raws):
    results = [{"id": p["id"], "expected_failure": p["expected_failure"], "raw_output": r, "latency_ms": 1.0}
               for p, r in zip(PROMPTS, raws)]
    return score_run(results, PROMPTS)


ALL_NULL = '{"model":null,"storage":null,"camera":null,"battery":null,"year":null}'


def test_report_shows_raw_column_and_both_effects():
    scores = {"raw": _scores(["prose", "prose"]), "baseline": _scores([GOOD, "prose"]), "guarded": _scores([GOOD, ALL_NULL])}
    meta = {"model": "gemini-test", "temperature": 0, "total": 2}
    md = report.build_report(scores, dict.fromkeys(scores, meta))

    assert "| Metric | Raw | Baseline | Guarded | Prompt effect | Guard effect |" in md
    assert "| Exact match (all 5 fields) % | 0 | 50 | 100 | +50 ✅ | +50 ✅ |" in md
    assert "| none | 1 | 0 | 100 | 100 | +100 ✅ | 0 |" in md
    assert "- **raw scored: 2/2**" in md


def test_report_works_without_raw(tmp_path, monkeypatch):
    payload = {"meta": {"model": "gemini-test"}, "results": [
        {"id": p["id"], "expected_failure": p["expected_failure"], "raw_output": GOOD, "latency_ms": 1.0} for p in PROMPTS
    ]}
    for name in ("baseline", "guarded"):
        (tmp_path / f"results_{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(report, "RUNS", {n: tmp_path / f"results_{n}.json" for n in ("raw", "baseline", "guarded")})
    monkeypatch.setattr(report, "REPORT_PATH", tmp_path / "report.md")
    monkeypatch.setattr(report, "load_prompts", lambda: PROMPTS)

    md = report.main()
    assert "| Metric | Baseline | Guarded | Change |" in md
    assert "Raw" not in md
