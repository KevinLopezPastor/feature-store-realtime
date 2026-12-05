# The /predict API. Data (Feast registry) is mounted at runtime, the model is fetched from MLflow at startup.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# git: week 1 is a git dependency. libgomp1: LightGBM's OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Install-time settings only: any change here re-runs the dependency layer below.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# Dependencies first, in their own layer: code edits do not reinstall Feast and MLflow.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY service ./service
COPY jobs ./jobs
COPY feature_repo ./feature_repo
RUN uv sync --frozen --no-dev

# Runtime settings after the install, so editing them does not reinstall dependencies.
# PYTHONUNBUFFERED: logs reach `docker compose logs` as they happen, not when a buffer fills.
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
EXPOSE 8000
# Two workers: /predict is CPU-bound (about 18 ms of pandas + LightGBM per request), and the GIL keeps one
# process on one core, which saturated near 50 rps. Each worker runs the lifespan, so it loads its own model
# and FeatureStore (about 370 MB and one model download each).
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
