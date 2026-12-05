# feature-store-realtime

![Architecture: aggregates job to the Feast offline store, materialization to Redis, the training path (point-in-time join, week 1's pipeline, MLflow) beside the serving path (FastAPI /predict, Redis, model), and the definitions both paths share](docs/architecture.png)

[![CI](https://github.com/KevinLopezPastor/feature-store-realtime/actions/workflows/ci.yml/badge.svg)](https://github.com/KevinLopezPastor/feature-store-realtime/actions/workflows/ci.yml)

One set of Feast feature definitions feeds both a point-in-time-correct training set and a FastAPI prediction
endpoint that reads Redis, and a test in CI proves that the two paths hand the model identical inputs.
It predicts NYC yellow taxi trip duration (TLC trip records, Jan to Mar 2024) with LightGBM, adding three Feast
features: a rolling 1-hour trip count and mean duration per pickup zone, and a historic mean speed per hour of week.
`/predict` answers in 27.4 ms at p95 under 50 requests per second.

The interactive version of the diagram is [docs/architecture.html](docs/architecture.html): click a component to open its source, pinned to a commit.
Week 2 of a 12-week MLOps roadmap; it builds on week 1's [mlops-pipeline](https://github.com/KevinLopezPastor/mlops-pipeline) (training code, MLflow registry).

## Demo

`make demo`, the real output (run 2026-12-05 against the API, Redis at T = 2024-03-15 18:00 UTC, week 1's MLflow):

```text
== 1/3  Skew test: 1,000 requests, training path vs /predict path, exact equality ==
2 passed, 1 warning in 34.54s

== 2/3  Busy, expired and keyless zone: offline (training) vs the live API ==

zone 237
  trip_count           offline=np.int64(341)                online=341
  mean_duration        offline=np.float64(13.190557006092247) online=13.190557006092247
  baseline_mean_speed  offline=np.float64(10.964847401318067) online=10.964847401318067
  duration_min_pred    offline=np.float64(12.600736673813165) online=12.600736673813165

zone 22
  trip_count           offline=np.int64(0)                  online=0
  mean_duration        offline=np.float64(nan)              online=None
  baseline_mean_speed  offline=np.float64(10.964847401318067) online=10.964847401318067
  duration_min_pred    offline=np.float64(19.044506972576002) online=19.044506972576002

zone 103
  trip_count           offline=np.int64(0)                  online=0
  mean_duration        offline=np.float64(nan)              online=None
  baseline_mean_speed  offline=np.float64(10.964847401318067) online=10.964847401318067
  duration_min_pred    offline=np.float64(19.044506972576002) online=19.044506972576002

== 3/3  Pickup 1 s before T: Redis cannot answer for that time, so the API refuses ==
  HTTP 422: pickup_datetime (2024-03-15T17:59:59+00:00) is outside active snapshot window [2024-03-15T18:00:00+00:00, 2024-03-15T18:15:00+00:00).
```

Zone 237 is busy, zone 22 has a row in Redis that is older than the 15-minute TTL, and zone 103 has no row at all.
Both paths agree to the last digit, the prediction included. A GIF of the same run is recorded by
[docs/demo.tape](docs/demo.tape) (`vhs docs/demo.tape`).

## What it does

Three features, defined once in [feature_repo/](feature_repo/) and computed by [jobs/compute_aggregates.py](jobs/compute_aggregates.py):

| Feature | Entity | Window | Stamp |
| --- | --- | --- | --- |
| `trip_count` | pickup zone | trailing 1 hour, by pickup time | window end, every 15 min, UTC |
| `mean_duration` | pickup zone | trailing 1 hour, by dropoff time | window end, every 15 min, UTC |
| `baseline_mean_speed` | hour of week (0 to 167, NYC local) | January 2024 | 2024-02-01 00:00 UTC, no TTL |

Zone features have a 15-minute TTL: a quiet zone with no trips in the last window reads as missing, then
`trip_count` becomes 0 and `mean_duration` stays null, in one helper both paths call
([src/feature_store_realtime/impute.py](src/feature_store_realtime/impute.py)).

**Training path.** [jobs/build_training_set.py](jobs/build_training_set.py) asks Feast for the features each trip
could have known at its pickup time (`get_historical_features`, a point-in-time join), in chunks of 1,000 rows,
and merges the result back onto the trips so rows Feast drops are imputed instead of lost.
[jobs/retrain.py](jobs/retrain.py) trains with week 1's own `train`, `evaluate` and `register` code (installed as a
pinned git dependency) and registers the model as `nyc-taxi-duration-lgbm-feast` in week 1's MLflow registry.

**Serving path.** [service/app.py](service/app.py) loads the model (alias `@serving`) and the Feast store once at
startup. `POST /predict` takes a pickup zone, a pickup time and week 1's trip inputs, reads both entities from Redis
in one call, applies the TTL and the imputation, builds week 1's features with the same function training used, and
returns the predicted duration together with the 3 feature values it used.

**Replay.** The data is from 2024, so "now" would make every feature stale. The API serves one Redis snapshot at time T
(`make snapshot`, default 2024-03-15 18:00 UTC) and only accepts pickup times in [T, T + 15 min); outside that window
it returns 422, because Redis keeps only the latest row per key and cannot answer for another time.

## Proving there is no skew

Skew was not hypothetical here; three sources of it showed up while building this:

- **TTL.** Offline, Feast drops a feature row older than the view's TTL (15 min). Online, Redis ignores the TTL and
  serves the last row it holds forever: a quiet zone still returned its 2024-04-01 01:45 row with the wall clock in 2026.
  The fix is one helper, `expire_stale`, that compares each online row's event timestamp with the request's as-of time.
- **Precision.** With `Float32` feature views, materialization rounded the online values (relative error up to
  3.6e-8) while training read the job's float64 Parquet. A LightGBM split threshold inside that gap would send a row
  to another leaf. The views are `Float64` now.
- **Time.** Redis keeps only the latest row per key, so it cannot answer "as of" any other moment. The API serves one
  snapshot T and refuses requests outside [T, T + 15 min).

[tests/test_skew.py](tests/test_skew.py) checks the two paths against each other, not against expectations
written by hand:

- 1,000 requests, distinct (zone, second) pairs inside the snapshot window, zones drawn from 1 to 265.
- **Offline side:** the training code (`fetch_features`, the merge-back, `impute`). **Online side:** the handler's own
  `online_features` and `model_input`, extracted from `/predict` so the test cannot drift from what serves.
- Exact equality on all 10 model columns (NaN equals null), identical dtypes, and bit-identical predictions from a
  small LightGBM fitted in the test. The test asserts that this model splits on all 3 Feast columns, so a wrong
  feature value cannot hide behind a model that ignores it.
- Pinned rows for every freshness branch, with expected values: a busy zone, a busy zone with no finished trip,
  a zone whose last row is exactly 15 min old (fresh) and the same zone 1 s later (expired), a stale zone, and a zone
  with no row. Changing `>` to `>=` in `expire_stale` fails exactly one row, the 15-minute edge.
- CI runs it against a Redis service container on synthetic Parquet that copies the real job's schema; locally it
  also runs on the real data against the loaded snapshot.

Point-in-time correctness of training is tested separately: [tests/test_training_set.py](tests/test_training_set.py)
compares Feast's output with an independent lookup (latest stamp at or before the request, age within the TTL),
including exact-stamp, exact-TTL, expired and twin requests.

## Results

MAE in minutes on March 2024 (week 1's test month), training on February. Same sampled rows for all three models.

| Run | Feast model (7 + 3 features) | Control (week 1's 7 features) | Week 1 `@champion` (about 6 M rows) | March paired diff, Feast minus control (SE) | Feb holdout paired diff (SE) |
| --- | --- | --- | --- | --- | --- |
| About 30 k train rows | 6.8907 | 6.7555 | 5.3621 | +0.135 (0.031) | +0.225 (0.066) |
| 100 k train, 50 k test (registry v3, served) | 6.2048 | 6.2275 | 5.3470 | -0.023 (0.018) | +0.067 (0.027) |

**Reading.** At 100 k training rows the three Feast features change MAE by about zero (-0.023 with a standard error of
0.018, about 1.3 standard errors from no effect), and on the February holdout they are slightly worse. With 30 k rows they hurt more, which fits
three extra noisy columns overfitting when rows are scarce; that is three points and one seed, not a learning curve.
Week 1's `@champion` still wins by about 0.86 minutes because it trained on about 60 times more rows. The fair
comparison is a full-data run (about 6.6 M rows, 5 to 7 hours of Feast retrieval on this laptop), which was not done:
the week's goal was consistent features, not a better model. The standard errors treat trips as independent, but trips
in the same zone and window share feature values, so they are optimistic.

## Latency

`POST /predict`, 50 requests per second for 60 s ([loadtest/predict.js](loadtest/predict.js), k6 2.4.0), random zones
inside the replay window. Target: p95 under 50 ms.

| Run | Workers | Power | p50 | p95 | p99 | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| Host, `make serve`, warm | 1 | not recorded | 11.3 ms | 14.5 ms | 89 ms | 0% |
| Container, through Docker Desktop's forwarded port | 1 | not recorded | 13.7 ms | 105.3 ms | 323 ms | 0% |
| Container, k6 inside the compose network | 1 | not recorded | 13.4 ms | 19.0 ms | 218 ms | 0% |
| Container, k6 inside the compose network | 1 | battery | 1.4 s | 3.1 s | 3.6 s | 0% |
| **Container, k6 inside the compose network (`make loadtest`)** | **2** | **plugged in** | **13.3 ms** | **27.4 ms** | 229 ms | **0%** |

A load test measures the whole machine. Docker Desktop's port forwarding (WSL to Windows) and battery mode each moved
p95 more than any code change did, so `make loadtest` runs k6 inside the compose network. One worker is CPU-bound at
about 18 ms per request (mostly pandas on a single row), so it saturates around 55 to 75 requests per second; two
uvicorn workers give the headroom. The p99 tail (about 220 ms) is not explained yet.

## Quick start

Needs Docker, [uv](https://docs.astral.sh/uv/), and week 1's stack running for MLflow
(`make up` in [mlops-pipeline](https://github.com/KevinLopezPastor/mlops-pipeline), AWS SSO login for its S3 artifacts).
The raw TLC Parquet files are read from week 1's `data/raw` (override with `RAW_DIR`).

```bash
uv sync
make features     # aggregates to data/features/*.parquet, then feast apply
make up           # Redis + the API container (builds the image)
make snapshot     # flush Redis, materialize up to T = SNAPSHOT (default 2024-03-15T18:00:00Z)
make test         # all tests, including the skew test on the real data
make loadtest     # k6, 50 rps for 60 s, fails if p95 >= 50 ms
make demo         # the 1-minute demo
```

Other targets: `make train` (retrain through week 1's pipeline), `make serve` (the API on the host instead of the
container; stop the container first, both use port 8000), `make lint`.

## Layout

```
feature-store-realtime/
├── feature_repo/                  # Feast: entities.py, features.py, feature_store.yaml
├── jobs/
│   ├── compute_aggregates.py      # raw trips -> rolling zone features + hour-of-week baseline (Parquet)
│   ├── materialize.py             # offline store -> Redis
│   ├── build_training_set.py      # get_historical_features, chunked, merge-back
│   └── retrain.py                 # Feast model vs control vs week 1 @champion, MLflow
├── src/feature_store_realtime/    # impute.py (shared TTL + imputation), entity_df.py (UTC, hour of week)
├── service/app.py                 # FastAPI /predict
├── tests/                         # test_skew.py, test_training_set.py, test_impute.py
├── scripts/parity_check.py        # 3 requests, offline vs the live API
├── loadtest/predict.js            # k6
├── docs/architecture.html         # archify diagram (and .png)
├── .github/workflows/ci.yml       # lint + tests with a Redis service
├── Dockerfile, docker-compose.yml # API image (2 workers), Redis + API
└── Makefile
```

## Lessons

- **Same TTL, two behaviours.** Offline drops expired rows, online serves them forever. The only visible symptom was a
  row count: requested vs returned.
- **Feast fails quietly.** It drops expired entity rows instead of returning nulls, and collapses entity rows that share
  a key and a timestamp. A merge-back with row-count and uniqueness checks was the only defence.
- **The online store has no "as of".** Replaying 2024 data needs a snapshot and a request window; checking the feature
  age alone catches only half of the cases.
- **Know which code answered.** A parity check against a two-day-old container running the old handler would have
  passed and proved nothing.
- **A test you have never seen fail is a hypothesis.** A one-line mutation proved the pinned rows catch the TTL edge.
- **A load test measures the whole machine.** Port forwarding and battery mode moved p95 more than the code did.

## Reading

- [Feast docs](https://docs.feast.dev/): feature views, entities, `get_historical_features`, materialization, Redis online store.
- [Feast quickstart](https://docs.feast.dev/getting-started/quickstart).
- Chip Huyen, *Designing Machine Learning Systems*, chapter 5 (feature engineering) and chapter 7 (training/serving skew).
- [FastAPI docs](https://fastapi.tiangolo.com/): lifespan events.
- [k6 docs](https://grafana.com/docs/k6/latest/).
