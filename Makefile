SHELL := bash

# The window `materialize` copies into Redis. The online store keeps the latest row per key inside it.
START ?= 2024-01-01
END ?= 2024-04-01

# Replay time T (UTC, on a 15-minute stamp): Redis holds the state as of T, the API accepts [T, T+15 min).
SNAPSHOT ?= 2024-03-15T18:00:00Z

# feature_repo/feature_store.yaml reads it. Commands run outside make need it exported too.
export REDIS_CONNECTION_STRING ?= localhost:6379
# docker compose reads it for the api service.
export SNAPSHOT_TS := $(SNAPSHOT)

.PHONY: up down features materialize snapshot train serve test lint loadtest demo

# Redis + the API container. MLflow and Postgres come from `make up` in the week 1 repo
# (needs `aws sso login --profile ml-roadmap`). Stop `make serve` first: both use port 8000.
up:
	docker compose up -d --build

down:
	docker compose down

# Aggregates to data/features/*.parquet, then register the definitions. `feast apply` moves no data.
features:
	uv run python -m jobs.compute_aggregates
	uv run feast -c feature_repo apply

# Offline Parquet to Redis for START..END (UTC).
materialize:
	uv run python -m jobs.materialize --start $(START) --end $(END)

# Redis skips writes older than what it holds, so flush the local store before loading an earlier time.
snapshot:
	docker compose exec redis redis-cli flushall
	$(MAKE) materialize END=$(SNAPSHOT)

serve:
	SNAPSHOT_TS=$(SNAPSHOT) uv run uvicorn service.app:app --port 8000

test:
	uv run pytest

lint:
	uv run ruff check . && uv run ruff format --check .

# 50 requests per second for 60 s against /predict; fails if p95 >= 50 ms.
# Default: k6 runs inside the compose network against the api container (`make up`), so Docker
# Desktop's port forwarding is not measured (it pushed p95 from 19 ms to 60-105 ms on this laptop).
# Host API instead (`make serve`): make loadtest BASE_URL=http://localhost:8000
K6_IMAGE ?= grafana/k6:2.4.0
COMPOSE_NETWORK ?= feature-store-realtime_default
loadtest:
ifdef BASE_URL
	k6 run -e BASE_URL=$(BASE_URL) loadtest/predict.js
else
	docker run --rm -i --network $(COMPOSE_NETWORK) -e BASE_URL=http://api:8000 \
		$(K6_IMAGE) run - < loadtest/predict.js
endif

# Not written yet: Thursday's wrapper, Sunday's demo.
train demo:
	@echo "make $@: not implemented yet (see docs/plan/week-02.md)"; exit 1
