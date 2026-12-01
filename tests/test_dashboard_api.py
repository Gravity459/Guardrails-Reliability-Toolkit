"""Dashboard: read-only API over saved results, no free text, no Gemini unless LIVE_MODE."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import dashboard_data, llm_client, main
from benchmark import report
from benchmark.run_utils import load_prompts
from benchmark.scorer import score_run

GOOD = '{"model":"Pixel 8","storage":"128GB","camera":"50MP","battery":"4575mAh","year":2023}'
ANSWER = json.loads(GOOD)
FAKE_PROMPTS = [
    {"id": "c1", "prompt": "Pixel 8 128GB", "expected_failure": "none", "answer": ANSWER},
    {"id": "c2", "prompt": "Pixel 8 again", "expected_failure": "none", "answer": ANSWER},
    {"id": "c3", "prompt": "Pixel 8 third", "expected_failure": "none", "answer": ANSWER},
    {"id": "e1", "prompt": "Source: ", "expected_failure": "empty input", "answer": "refuse"},
]
ALL_NULL = '{"model":null,"storage":null,"camera":null,"battery":null,"year":null}'
MADE_UP = '{"model":"Pixel 8","storage":null,"camera":null,"battery":null,"year":null}'


@pytest.fixture(autouse=True)
def _no_gemini():
    # Any Gemini call would fail the test.
    with patch.object(llm_client.client.models, "generate_content", side_effect=AssertionError("Gemini called")):
        yield
    dashboard_data.load.cache_clear()


@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    """Temp results files: raw gets c2 wrong (string year) and makes up a model on e1."""
    outputs = {
        "raw": {"c1": GOOD, "c2": GOOD.replace("2023", '"2023"'), "c3": GOOD, "e1": MADE_UP},
        "baseline": {"c1": GOOD, "c2": GOOD, "c3": GOOD, "e1": ALL_NULL},
        "guarded": {"c1": GOOD, "c2": GOOD, "c3": GOOD, "e1": ALL_NULL},
    }
    latency = {"raw": 100.0, "baseline": 200.0, "guarded": 300.0}
    runs = {}
    for name, outs in outputs.items():
        results = [
            {"id": p["id"], "expected_failure": p["expected_failure"], "raw_output": outs[p["id"]],
             "latency_ms": latency[name], "model_used": "gemini-test", "error": None}
            for p in FAKE_PROMPTS
        ]
        path = tmp_path / f"results_{name}.json"
        path.write_text(json.dumps({"meta": {"model": "gemini-test"}, "results": results}), encoding="utf-8")
        runs[name] = path
    monkeypatch.setattr(report, "RUNS", runs)
    monkeypatch.setattr(dashboard_data, "load_prompts", lambda: FAKE_PROMPTS)
    dashboard_data.load.cache_clear()
    return runs


client = TestClient(main.app)


# --- no open proxy -----------------------------------------------------------

def test_chat_endpoint_is_gone():
    assert client.get("/chat", params={"prompt": "write me a poem"}).status_code == 404


def test_no_public_route_takes_free_text():
    params = {p.name for r in main.app.routes for p in getattr(getattr(r, "dependant", None), "query_params", [])}
    assert params == {"category", "exclude"}


def test_page_is_served():
    resp = client.get("/")
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("text/html")
    assert "Replay Arena" in resp.text and "<!doctype html>" in resp.text
    assert "Design mockup" not in resp.text


# --- chips ---------------------------------------------------------------------

def test_every_prompt_maps_to_exactly_one_chip():
    prompts = load_prompts()
    owners = {t: [c for c, (_, types) in dashboard_data.CHIPS.items() if t in types]
              for t in {p["expected_failure"] for p in prompts}}
    assert {t: o for t, o in owners.items() if len(o) != 1} == {}
    counts = client.get("/api/categories").json()
    assert [c["id"] for c in counts] == list(dashboard_data.CHIPS)
    assert sum(c["count"] for c in counts) == len(prompts)


# --- summary -------------------------------------------------------------------

def test_summary_matches_the_scorer_on_real_results():
    s = client.get("/api/summary").json()
    for name, path in report.RUNS.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        overall = score_run(payload["results"], load_prompts())["overall"]
        for key in dashboard_data.SUMMARY_METRICS:
            assert s["runs"][name][key] == overall[key], (name, key)
    kf = s["key_figures"]
    assert kf["prompt_effect_pts"] == round(s["runs"]["baseline"]["exact_match_pct"] - s["runs"]["raw"]["exact_match_pct"], 1)
    assert kf["guard_effect_pts"] == 0.0
    assert sum(c["prompts"] for c in s["chips"]) == 200


def test_summary_key_figures_and_chips(fake_results):
    s = client.get("/api/summary").json()
    assert s["runs"]["raw"]["exact_match_pct"] == 50.0  # c2 (string year) and e1 (made up) wrong
    assert s["key_figures"] == {
        "prompt_effect_pts": 50.0,
        "guard_effect_pts": 0.0,
        "hallucination_baseline_pct": 0.0,
        "hallucination_guarded_pct": 0.0,
        "guard_p95_change_pct": 50,  # 200 -> 300 ms
    }
    chips = {c["id"]: c for c in s["chips"]}
    assert chips["clean"]["prompts"] == 3
    assert chips["clean"]["exact_match_pct"]["raw"] == 66.7
    assert chips["not_a_phone"]["exact_match_pct"] == {"raw": 0.0, "baseline": 100.0, "guarded": 100.0}


def test_missing_results_file_leaves_that_run_out(fake_results):
    fake_results["raw"].unlink()
    dashboard_data.load.cache_clear()
    s = client.get("/api/summary").json()
    assert set(s["runs"]) == {"baseline", "guarded"}
    assert s["key_figures"]["prompt_effect_pts"] is None
    assert set(client.get("/api/sample").json()["runs"]) == {"baseline", "guarded"}


# --- sample --------------------------------------------------------------------

def test_sample_card_has_values_and_scorer_status(fake_results):
    card = client.get("/api/sample", params={"category": "not_a_phone"}).json()
    assert card["id"] == "e1" and card["trap"] == "empty input" and card["refuse"] is True
    assert card["answer"] == dict.fromkeys(ANSWER)
    raw = card["runs"]["raw"]
    assert raw["values"]["model"] == "Pixel 8"
    assert raw["status"]["model"] == "hallucinated" and raw["status"]["year"] == "correct_null"
    assert raw["latency_ms"] == 100.0 and raw["model_used"] == "gemini-test"
    assert card["runs"]["baseline"]["exact_match"] is True


def test_unusable_output_is_marked_invalid(fake_results):
    for _ in range(30):
        card = client.get("/api/sample", params={"category": "clean"}).json()
        if card["id"] == "c2":
            break
    raw = card["runs"]["raw"]
    assert set(raw["status"].values()) == {"invalid"} and raw["unusable_output"]


def test_sample_respects_category_and_exclude(fake_results):
    for _ in range(30):
        card = client.get("/api/sample", params={"category": "clean", "exclude": "c1"}).json()
        assert card["chip"] == "clean" and card["id"] != "c1"
    # A pool of one still answers, even when that one is excluded.
    assert client.get("/api/sample", params={"category": "not_a_phone", "exclude": "e1"}).json()["id"] == "e1"


def test_unknown_or_oversized_inputs_are_rejected():
    assert client.get("/api/sample", params={"category": "poems"}).status_code == 400
    assert client.get("/api/sample", params={"category": "x" * 100}).status_code == 422
    assert client.get("/api/sample", params={"exclude": "x" * 100}).status_code == 422


# --- live mode -----------------------------------------------------------------

def test_extract_does_not_exist_without_live_mode(monkeypatch):
    monkeypatch.delenv("LIVE_MODE", raising=False)
    off = TestClient(main.create_app())
    assert off.post("/extract", json={"prompt_id": "normal-001"}).status_code == 404


def test_extract_takes_prompt_ids_only_and_is_capped(fake_results, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "live_extract", lambda prompt: calls.append(prompt) or {"raw_output": GOOD, "model_used": "gemini-test"})
    monkeypatch.setattr(main, "LIVE_DAILY_CAP", 2)
    live = TestClient(main.create_app(live=True))

    assert live.post("/extract", json={"prompt_id": "nope"}).status_code == 404
    assert live.post("/extract", json={"prompt": "write me a poem"}).status_code == 422
    assert live.post("/extract", json={"prompt_id": "c1", "prompt": "free text"}).status_code == 422
    assert live.post("/extract", json={"prompt_id": "c1"}).json() == {"id": "c1", "raw_output": GOOD, "model_used": "gemini-test"}
    assert live.post("/extract", json={"prompt_id": "c2"}).status_code == 200
    assert live.post("/extract", json={"prompt_id": "c3"}).status_code == 429
    assert calls == ["Pixel 8 128GB", "Pixel 8 again"]  # the saved prompt text, never visitor text


def test_live_mode_env_switch(monkeypatch):
    monkeypatch.setenv("LIVE_MODE", "1")
    assert any(getattr(r, "path", "") == "/extract" for r in main.create_app().routes)
