"""Dashboard: one static page plus a read-only API over the saved benchmark results.

No public route takes free text or calls Gemini, so visitors can't spend the
API key. They can only pick one of the fixed prompts (by chip, at random).

POST /extract (a live baseline call for a fixed prompt id) exists only when
LIVE_MODE=1, and is capped at LIVE_DAILY_CAP calls per day for the whole server.

Run: uv run uvicorn app.main:app   then open http://127.0.0.1:8000/
"""

from __future__ import annotations

import os
import threading
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from app import dashboard_data

PAGE = Path(__file__).resolve().parent / "static" / "dashboard.html"
LIVE_DAILY_CAP = 50


class DailyCap:
    """Global in-memory counter that resets each day (thread-safe)."""

    def __init__(self, limit: int):
        self.limit = limit
        self.day = date.today()
        self.used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if date.today() != self.day:
                self.day, self.used = date.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # prompt ids only, never free text
    prompt_id: str = Field(max_length=64)


def live_extract(prompt: str) -> dict:
    """The baseline path (rules prompt, temperature 0, with fallback)."""
    from benchmark import baseline_runner  # imported lazily: only live mode needs Gemini

    return baseline_runner.call(prompt)


def create_app(live: bool | None = None) -> FastAPI:
    if live is None:
        live = os.getenv("LIVE_MODE") == "1"
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/api/summary")
    def summary() -> dict:
        return dashboard_data.summary()

    @app.get("/api/categories")
    def categories() -> list[dict]:
        return dashboard_data.categories()

    @app.get("/api/sample")
    def sample(
        category: str | None = Query(default=None, max_length=32),
        exclude: str | None = Query(default=None, max_length=64),
    ) -> dict:
        if category is not None and category not in dashboard_data.CHIPS:
            raise HTTPException(status_code=400, detail="unknown category")
        return dashboard_data.random_card(category, exclude)

    if live:
        cap = DailyCap(LIVE_DAILY_CAP)
        app.state.live_cap = cap

        @app.post("/extract")
        def extract(body: ExtractRequest) -> dict:
            prompt = dashboard_data.load()["by_id"].get(body.prompt_id)
            if prompt is None:
                raise HTTPException(status_code=404, detail="unknown prompt id")
            if not cap.take():
                raise HTTPException(status_code=429, detail="daily live-call cap reached")
            result = live_extract(prompt["prompt"])
            return {"id": prompt["id"], "raw_output": result["raw_output"], "model_used": result["model_used"]}

    return app


app = create_app()
