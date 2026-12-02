# Read-only dashboard: serves the saved benchmark results, 0 Gemini calls.
#   docker build -t guardrails-dashboard .
#   docker run --rm -p 8000:8000 guardrails-dashboard
# Live mode (optional) needs the key at run time, never baked into the image:
#   docker run --rm -p 8000:8000 --env-file .env -e LIVE_MODE=1 guardrails-dashboard

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

COPY app/ app/
COPY benchmark/ benchmark/

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
