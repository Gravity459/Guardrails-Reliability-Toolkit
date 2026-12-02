"""CI gate: score thresholds, report.md freshness, README table freshness."""

import json
import os
import subprocess
import sys

import pytest

from benchmark import eval_gate, report, update_readme
from benchmark.scorer import score_run

GOOD = '{"model":"Pixel 8","storage":"128GB","camera":"50MP","battery":"4575mAh","year":2023}'
ANSWER = json.loads(GOOD)
ALL_NULL = '{"model":null,"storage":null,"camera":null,"battery":null,"year":null}'
PROMPTS = [{"id": f"p{i}", "prompt": f"Pixel 8 #{i}", "expected_failure": "none", "answer": ANSWER} for i in range(10)]
PROMPTS.append({"id": "e", "prompt": "Source: ", "expected_failure": "empty input", "answer": "refuse"})


def _run(outputs: dict[str, str]) -> dict:
    results = [{"id": p["id"], "expected_failure": p["expected_failure"],
                "raw_output": outputs.get(p["id"], GOOD if p["id"] != "e" else ALL_NULL), "latency_ms": 1.0}
               for p in PROMPTS]
    return score_run(results, PROMPTS)


def _scores(**guarded_outputs) -> dict:
    return {"raw": _run({f"p{i}": "prose" for i in range(10)}), "baseline": _run({}), "guarded": _run(guarded_outputs)}


# --- thresholds ---------------------------------------------------------------

def test_gate_passes_on_good_runs_and_ignores_raw():
    assert eval_gate.check(_scores()) == []


def test_gate_fails_on_low_exact_match_and_invalid_json():
    failures = eval_gate.check(_scores(p0="prose", p1="prose"))  # 9/11 exact, 2 unusable
    assert any(f.startswith("guarded exact_match_pct = 81.8") for f in failures)
    assert any(f.startswith("guarded valid_json_pct") for f in failures)
    assert not any(f.startswith("baseline") for f in failures)


def test_gate_fails_on_hallucination():
    made_up = '{"model":"Pixel 8","storage":null,"camera":null,"battery":null,"year":null}'
    failures = eval_gate.check(_scores(e=made_up))  # 1 of 5 null fields filled = 20%
    assert any(f.startswith("guarded hallucination_pct = 20.0") for f in failures)


def test_gate_on_the_real_saved_results():
    scores, _ = report.load_scores()
    assert eval_gate.check(scores) == []


# --- report.md --check --------------------------------------------------------

@pytest.fixture
def fake_report(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "load_scores", lambda: (_scores(), dict.fromkeys(("raw", "baseline", "guarded"), {})))
    monkeypatch.setattr(report, "REPORT_PATH", tmp_path / "report.md")
    return tmp_path / "report.md"


def test_report_check_fails_when_stale_and_passes_after_writing(fake_report):
    fake_report.write_text("old report\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="out of date"):
        report.main(["--check"])
    assert fake_report.read_text(encoding="utf-8") == "old report\n"  # --check writes nothing
    report.main([])
    report.main(["--check"])  # no exit


def test_real_report_md_is_up_to_date():
    report.main(["--check"])


# --- README table -------------------------------------------------------------

README = f"# Title\n\nIntro.\n\n{update_readme.START}\nstale\n{update_readme.END}\n\n## Next\n"


def test_readme_block_is_replaced_and_the_rest_kept():
    new = update_readme.updated_readme(README, _scores())
    assert new.startswith("# Title\n\nIntro.\n\n") and new.endswith("\n\n## Next\n")
    assert "| Metric | Raw | Baseline | Guarded | Prompt effect | Guard effect |" in new
    assert "| Exact match (all 5 fields) % | 9.1 | 100 | 100 | +90.9 ✅ | 0 |" in new
    assert update_readme.updated_readme(new, _scores()) == new  # stable


def test_readme_check_fails_when_stale(tmp_path, monkeypatch):
    path = tmp_path / "README.md"
    path.write_text(README, encoding="utf-8")
    monkeypatch.setattr(update_readme, "README_PATH", path)
    monkeypatch.setattr(report, "load_scores", lambda: (_scores(), {}))
    with pytest.raises(SystemExit, match="out of date"):
        update_readme.main(["--check"])
    update_readme.main([])
    update_readme.main(["--check"])


def test_readme_without_markers_is_an_error():
    with pytest.raises(SystemExit, match="RESULTS:START"):
        update_readme.updated_readme("# No markers\n", _scores())


def test_real_readme_table_is_up_to_date():
    update_readme.main(["--check"])


# --- Docker contract ------------------------------------------------------------

def test_dashboard_starts_without_an_api_key():
    # The Docker image ships no key; the read-only dashboard must still import.
    env = {k: v for k, v in os.environ.items() if k not in {"LLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"}}
    code = "import dotenv; dotenv.load_dotenv = lambda *a, **k: False; import app.main"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-500:]
