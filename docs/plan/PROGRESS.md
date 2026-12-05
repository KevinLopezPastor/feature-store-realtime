# Week 2 progress

## Done when

- [x] Training uses `get_historical_features` with no future leakage (test asserts timestamps). Proof: `uv run pytest tests/test_training_set.py -q -k oracle` (1 passed 2026-11-26; full suite 10 passed). The test compares Feast's output with an independent Parquet lookup (latest stamp <= request, age <= TTL), including exact-stamp, exact-TTL, expired and twin requests.
- [x] `/predict` p95 under 50 ms locally at 50 requests per second. Proof: `make up`, then `make loadtest` (k6 2.4.0 inside the compose network, 60 s at 50 rps): p95 27.4 ms, p50 13.3 ms, 0 of 2,999 failed (2026-12-03; API container with 2 uvicorn workers, laptop plugged in, 3.8 GB available, week 1's stack stopped after the API loaded the model). Conditions and the other runs in the 2026-12-03 session.
- [x] Skew test passes in CI. Proof: [run 47525020071](https://github.com/KevinLopezPastor/feature-store-realtime/actions/runs/47525020071) on `ae453da` (2026-12-05): `13 passed, 1 skipped`; the skip is the real-data case (`data/features not present (CI)`). `tests/test_skew.py`: 1,000 (zone, as_of) requests in [T, T+15 min), offline training path vs `/predict` path on synthetic Parquet + a Redis service container, exact equality on all 10 model columns, dtypes and tiny-LightGBM predictions, plus pinned TTL-edge expectations. Locally `make test` also runs the real-data case against the 18:00Z snapshot (14 passed).
- [x] README shows the archify PNG and the latency table. Proof: [README.md](../../README.md) opens with `docs/architecture.png` and has the 5-run latency table with conditions (2026-12-05). No demo GIF: a `make demo` transcript stands in for it (see the 2026-12-06 session).

## Baseline from week 1

- Week 1 `@champion`: `nyc-taxi-duration-lgbm` v2 (run `62ed758d729043d78d87a0643b56346a`), test set = March 2024
  - MAE: **5.4802** (week 1's promotion metric; this week compares on MAE, a challenger must beat it by the 1% margin to be called better)
  - RMSE capped at 120 min: 6.9655 (secondary, report only)
  - RMSE raw: 31.0753 (dominated by the heavy tail; report only)
  - Lineage: data hash `1e82f1da...`, commit `6213abc`, `git_dirty=True` (so this run is not strictly reproducible)
- MLflow tracking URI: http://localhost:5000 (week 1's stack, artifacts in S3 via `--serve-artifacts`)
- Compare on the same split (train < 2024-03-01, test = March) and the same MAE from week 1's `evaluate`, or the comparison is meaningless.

## Carry-over from week 1

- Keep splitting by date (train before 2024-03-01, test = March), now also for the point-in-time join.
- SSO credential expiry: skipping the `~/.aws` mount fix. If a run freezes at `log_model` or MLflow logs `ExpiredToken`, run `aws sso login --profile ml-roadmap`, then `make down && make up` in week 1's repo.
- Week 1 finding: the Pandera gate checks duration and zone but not the pickup date, so rows dated 2003 and 2009 pass it (found in week 2's aggregates job).
- Registry: 20 versions of `nyc-taxi-duration-lgbm`, all MAE 5.4802, `@champion` = v2. Kept as lineage evidence. Always load `@champion`, never "latest".
- Week 1 packaging gap (found 2026-11-22): `taxi.validate` imports `schemas.trips`, but `schemas/` sits at week 1's repo root and is not installed with the dependency. Week 2 imports only work with `PYTHONPATH=../mlops-reproducible-pipeline`. Update 2026-11-24: this now blocks pytest (collecting `tests/test_training_set.py` fails with `No module named 'schemas'` unless `PYTHONPATH=../mlops-reproducible-pipeline`), and "skew test passes in CI" is a Done-when item. FIXED 2026-11-26 (Kevin chose (a)): week 1's `schemas/` moved to `src/taxi/schemas/` (import `from .schemas.trips`, `dvc.yaml` dep covered by `src/taxi`, README paths, pytest `pythonpath` crutch removed). Week 1: 13 tests pass without it. Week 2: after `uv sync --reinstall-package mlops-reproducible-pipeline`, `import taxi.validate` and the 10 tests work with no `PYTHONPATH`, so CI needs none. Not committed in week 1 yet; the next `dvc repro` there re-runs the training stage once (dvc.lock still lists the old `schemas` path).
- DECIDED 2026-11-26 (Kevin, option A): week 2's models live in their own entry `nyc-taxi-duration-lgbm-feast`. `@champion` there is gated by `decide_promotion` (beat week 1's re-scored `@champion` by the 1% margin on the same March rows) and stays unset until that happens. The API loads a separate alias `serving`, set by hand on the chosen version (currently v3). Friday's handler must load `models:/nyc-taxi-duration-lgbm-feast@serving`, never "latest".

## Feature design decisions

- Windowing: trip count by pickup time; mean duration by dropoff time. Each row stamped with the window END (data time, not job time), UTC.
- Cadence: 15-minute step, 1-hour trailing window.
- Baseline (historic mean speed per hour of week, NYC local time): computed from Jan 2024, stamped 2024-02-01 00:00 UTC, no TTL.
- Training on February only, test = March. Control run: week 1's 7-feature model on February only, so the effect of the Feast features is isolated. Document both in the README.
- DST (2024-03-10): `tz_localize(..., nonexistent="shift_forward")`. Count and log the shifted rows in the job.
- Empty zone-windows: sparse rows (no zero rows), TTL = cadence = 15 min for both rolling features, so an empty window expires to null (a longer TTL returns a stale row from an earlier window). Count nulls are imputed to 0 and duration nulls stay null, in one shared helper.
- Tested 2026-11-03 (offline, real data, zone 22): a request exactly 15 min after a stamp still gets the row (inclusive); at 16 min the ENTITY ROW IS DROPPED from `get_historical_features`, not returned as null. Training would silently lose requests in quiet zones. Decision (Kevin): A) keep rows sparse; after `get_historical_features`, left-merge the result back onto the entity dataframe and impute (count to 0, duration stays null), with a test asserting output rows == input rows. Not B (dense rows).
- Tested 2026-11-03 (online, after `make materialize`): Redis holds one latest row per key (430 = 262 zones + 168 hours). `get_online_features` does NOT apply the TTL: zone 22 still returns its last row (2024-04-01 01:45, trip_count 1) with the wall clock in 2026. Offline drops expired rows, online serves them forever: that is skew. Fix: the shared helper (imputation + freshness) compares the `__ts` event timestamp from the online response with the request's as-of time and treats an age over 15 min as missing, in training and in `/predict`.
- Friday decision: the freshness check needs a reference time. The data is from 2024, so wall-clock "now" would make everything stale; `/predict` takes an explicit as-of time (replay).
- Unknown zone (9999) returns nulls, not an error; the `/predict` handler should validate zone ids (1 to 265) instead of silently imputing 0.
- Imputation (count to 0, duration left null) lives in one shared helper used by training and `/predict`.
- Date bounds in the batch job: pickups strictly within Jan 1 to Mar 31, 2024, dropoffs before Apr 2, 2024. Raw files hold bogus years (2003, 2009) that made `resample` build empty 15-minute bins spanning decades.
- Baseline speed = total distance / total hours per hour of week (not the mean of per-trip speeds). Trips over 100 miles or 80 mph are dropped before summing; without the rule one hour came out at 161 mph. Result: 9.3 to 25.7 mph, median 12.9.
- Measured 2026-11-22/23 (Feast file offline store, `get_historical_features`): memory grows about 1 MB per entity row per call (1,000 rows peak 1.4 GB, 2,000 rows 2.3 GB, 8,000 or 65,898 in one call killed, exit 137, on a 7.6 GB box); time is about 3 s fixed plus 2.8 ms per row. A narrow time window did NOT reduce memory (no pushdown seen), so chunk by row count (`CHUNK_SIZE` = 1,000). Chunked output equals one-shot output (checked on 2 days). The 65,898-row smoke sample ran in 66 chunks, 4 min 22 s, rows in == rows out. The full 6.6 M rows would take about 5 h: decide before the full run (sample of trips, or fewer distinct entity keys).
- Smoke sample (65,898 trips) after the merge-back: 484 rows (0.73%) were dropped by Feast and come back with ALL features null, `baseline_mean_speed` included (null count identical to `trip_count`, every row), though the baseline view has no TTL. Another 171 rows have `trip_count` but null `mean_duration` (count by pickup time, duration by dropoff time). Serving would still return the baseline from Redis for those requests: skew unless the baseline is fetched so it cannot be dropped with the zone view.
- Found 2026-11-23: Feast collapses entity rows that share the same join key and event_timestamp (here zone + second) and returns ONE of them. Trip 21119 (zone 237, 18:11:26) came back null in a chunk that also held its twin 21652; alone, or with the twin removed, it came back with trip_count 365. With the merge-back on `trip_id` the lost twin would be imputed to count 0 while the real value is 365: silent corruption. 24 rows of the 65,898 sample are 2nd copies of a (zone, timestamp). Grows faster than linearly with trips per second; not measured at full scale. A null after the merge-back therefore means "expired" OR "collapsed twin" OR "dropped with another view"; the helper must not treat them all as expiry.
- Thursday results (2026-11-26), MAE on March unless noted. `jobs/retrain.py` logs the Feast model, the 7-feature control on the same rows, week 1's `@champion` re-scored on the same rows, and the paired per-row |error| difference (Feast minus control; negative = Feast better).

  | Run | Feast | Control | Champion on same rows | March paired diff (SE) | Feb holdout paired diff (SE) |
  | --- | --- | --- | --- | --- | --- |
  | Smoke, about 30 k train rows (registry v1, v2) | 6.8907 | 6.7555 | 5.3621 | +0.135 (0.031) | +0.225 (0.066) |
  | 100 k train, 50 k test (registry v3) | 6.2048 | 6.2275 | 5.3470 | -0.023 (0.018) | +0.067 (0.027) |

  Reading: Feast's effect on MAE at this scale is about zero (within roughly +/-0.04), not a gain. The gap closes as training rows grow (consistent with a learning-curve effect: 3 extra noisy columns overfit when rows are scarce; 3 points, one seed, not proven). The level-shift hypothesis (absolute `trip_count` higher in March) is not supported: Feast does not help in February and hurt in March. The SEs assume independent rows; trips in one zone-window share feature values, so they are optimistic. The champion still wins by about 0.86 because it trained on about 6 M rows; a fair comparison needs the full-data run (about 5 to 7 h of retrieval), parked as a stretch idea. The re-scored champion differs from its recorded 5.4802 by 0.12 on 35 k rows (sampling noise), 0.13 on 50 k.
- Dtypes: SETTLED 2026-12-02 (Kevin): `mean_duration` and `baseline_mean_speed` views moved to Float64. With Float32, `materialize` rounded the online values (relative difference up to 3.6e-8, within half a float32 step), while offline read the job's float64 Parquet. After `feast apply` + `make snapshot`, `scripts/parity_check.py` prints identical digits on both paths, so the skew test can assert exact equality (offline NaN == online None). No retrain: v3 trained on the float64 offline values. Reason it matters: a LightGBM split threshold inside the rounding gap would route a row to another leaf. `trip_count` stays Int32 (exact either way).
- `/predict` replay contract (Kevin, decision A3): the API serves one Redis snapshot T (`SNAPSHOT_TS`, on a 15-minute stamp, not before the baseline stamp) and returns 422 unless T <= as_of < T + 15 min. Why: Redis keeps one row per key, so for as_of < T a busy zone holds a future row while a quiet zone does not (the error would depend on the zone), and from T + 15 offline can pick a newer row than Redis has. `expire_stale` raises `FutureFeatureError` on negative age; inside the window that means Redis and `SNAPSHOT_TS` disagree, so the handler returns 500 and logs it. Redis skips writes not newer than what it holds, so `make snapshot` flushes before materializing to T.
- Week 1 inputs at serving (Kevin, decision B): `/predict` calls week 1's `features.fn` with a dummy `duration_min` (about 3 ms per request), so a change in week 1's derivation cannot skew serving; the pinned git dependency stops such a change from reaching a running model unannounced. Handler is `def` (decision C): blocking Redis and LightGBM calls run in the threadpool, not on the event loop.
- Skew test design (Kevin, 2026-12-05): requests sampled as distinct (zone, second) pairs inside the one-snapshot window [T, T+15 min), not trips across the quarter; pinned rows for each freshness branch (busy, busy with null duration, boundary at 0 s and 1 s, stale, keyless) with expected values, so parity cannot pass vacuously; the online side calls the handler's own `online_features` and `model_input` (extracted from `predict()`), the offline side the training path (`assemble_training_set`); a 5-tree LightGBM fitted in the fixture, asserted to have gain on all 3 Feast columns, makes prediction equality meaningful without MLflow. Separate Redis db 1 so the test never touches the API's snapshot in db 0.
- Twin collapse, NOT tested by the skew test (corrected 2026-12-05): 395 of the 1,000 skew-test rows share a second with another zone, and none lost `baseline_mean_speed`. That says nothing about Feast: `fetch_features` already sends Feast unique `(PULocationID, event_timestamp)` keys for the zone view and one row per `hour_of_week` for the baseline view, then merges back ([build_training_set.py](../../jobs/build_training_set.py) lines 64-122). Feast never sees a twin on this path. The 2026-11-23 finding stays as measured; the shared-second rows only confirm the de-duplication + merge-back works.
- Mutation check (2026-12-05): changing `age > ZONE_TTL` to `>=` in `expire_stale` makes the skew test fail on exactly 1 of 1,000 rows, the pinned boundary row (zone 101 at T: online 0, offline 238). The random sample alone would likely have missed it.
- Request schema: zone ids 1 to 265; `vendor_id` and `ratecode_id` are `Literal` lists copied from the model's training categories (unknown values were silently treated as missing by LightGBM). Revisit them on every retrain.

## Stretch ideas (parked)

- Full-data run of `jobs/retrain.py` (Feb train, March test, about 6.6 M rows, 5 to 7 h of Feast retrieval) to make the champion comparison fair. Skipped 2026-11-26: the plan only asks for the comparison, not for beating the champion.
- Per-feature ablation (each Feast column alone) and feature importance, to see which of the 3 columns adds noise.
- Several seeds per sample size, to turn the 3-point learning curve into a real one.
- `/predict` latency tail (host, 1 uvicorn worker, 50 rps, 60 s): cold run p95 14.6 ms, p99 170 ms, max 319 ms; warm rerun p95 14.5 ms, p99 89 ms, max 272 ms. Warm-up explains part of p99, not all. Suspects: Feast registry refresh blocking requests (`cache_ttl_seconds` unset), GC pauses from per-request DataFrames. p95 meets the target, so not chased (2026-12-02). Also present in the container (p99 218 to 229 ms), so it is the app, not Docker.
- Cheaper `/predict` handler: about 18 ms of CPU per request, mostly pandas on one row (`features.fn` 3.2 ms, `expire_stale` + `impute` 2.4 ms, `localize` 0.8 ms, Redis 0.5 ms; DataFrame building, `pd.concat` and LightGBM `predict` on a DataFrame not timed, about 11 ms). Fewer DataFrames or a NumPy predict would cut it, but trades against decision B. 2 workers solved the target instead (2026-12-03).
- Model in the image (`mlflow models download` before `docker build`): no MLflow at runtime, one image = one model version, no per-worker download. Skipped 2026-12-02 for `--allowed-hosts` (option 1).

- Mount `~/.aws` read-only with `AWS_PROFILE` in week 1's MLflow service so boto3 refreshes SSO credentials itself (skipped on 2026-11-01). Hit again on 2026-12-03: after 23 h, MLflow's artifact proxy returned 500 and the API container exited at startup (`Exited (3)`); third time this week. Decide whether to do it now.

## Sessions

### 2026-12-06: Sun block (README, `make demo`, `make train`), worked 2026-12-05

**Done**
- [README.md](../../README.md): archify PNG and CI badge on top, pitch, `make demo` transcript, features, training and serving paths, replay, "Proving there is no skew", results with a plain reading (no gain at 100 k rows; champion wins on about 60x the rows; full-data run not done), latency table with conditions, quick start, layout, lessons, reading. Done-when box 4 ticked: all 4 done.
- [Makefile](../../Makefile): `make train` (`jobs.retrain`) and `make demo` (API check, then 3 beats: skew test, parity on busy/expired/keyless zones against the live API, 422 one second before T). Ran in 1 min 18 s, all beats as expected.
- [docs/demo.tape](../demo.tape) for vhs (Framerate 10, PlaybackSpeed 2.5).

**Who wrote what**
- Kevin: the outline approval, honest results, the demo beats, option (b) speed-up, the tape settings for the retry, skipping the GIF.
- Claude: README (all sections, at Kevin's request, including the pitch, the skew section, the results reading and the lessons), `make train`/`make demo`, the tape, PROGRESS edits.

**Lessons**
- vhs on a 7.6 GB WSL box: recording works, but ffmpeg's GIF render was OOM-killed twice (`signal: killed`, about 2 GB free with week 1's stack, Redis and the API running). Under vhs the demo also ran 2x slower (2:48 vs 1:18).

**Open**
- Demo GIF: re-record with `vhs docs/demo.tape` after stopping week 1's stack once the API has loaded the model, or capture the window with ScreenToGif; then put it under the badge with its speed-up in the caption.
- Correction to 2026-12-05: `make up` runs `docker compose up -d --build`, so it rebuilds the stale `api` image itself; a separate `docker compose build api` is only needed with plain `docker compose up`.
- Kevin should read the README's skew section and results reading and change anything he would not say himself (written by Claude at his request).
- Publish: push, check the README renders on GitHub (PNG, tables, transcript), write the post.
- Earlier opens (2026-12-03, 2026-12-05) still stand.

**Next step**
- Week 2 is done once pushed. Then the week 3 plan.

### 2026-12-05: Sat block done (skew test, CI, archify diagram)

**Done**
- [service/app.py](../../service/app.py): `predict()` split into `online_features(store, entity_df)` (batched `get_online_features` + `expire_stale` + `impute`) and `model_input(raw_trip_df, feast_df, feature_names)` with a row-count guard after week 1's `features.fn` (a dropped row would make the positional `concat` misalign silently). Behaviour unchanged: `parity_check.py` on the host API gives Friday's exact values (12.600736673813165, 19.044506972576002).
- [tests/test_skew.py](../../tests/test_skew.py): synthetic and real-data cases (design and findings in "Feature design decisions"). Synthetic Parquet copies the real job's dtypes (`PULocationID` int32, `hour_of_week` int64).
- [.github/workflows/ci.yml](../../.github/workflows/ci.yml): Redis 7 service, `uv sync --locked`, ruff check + format check, `pytest -rs`. First run green (box 3 ticked).
- [docs/architecture.html](../architecture.html) and [docs/architecture.png](../architecture.png): archify 3.3.4 diagram, 17 components, 30 source ranges pinned to `901e90f` and verified by `finalize` (validate, deliver, check, browser-check all pass). Layout: data prep on top, training path left, serving path right, "Shared by both paths" band (Feast definitions, `impute.py`, week 1 package) with arrows into both. Editable source: `.archify/architecture-feature-store-20261205-134025/candidate.json`. Kevin kept layout v2: 8 named crossings remain, all between dashed "uses" arrows; a far-right reroute of MLflow -> `/predict` was measured (net -1 crossing, 2 new ones, rejected by the showcase gate) and dropped.

**Who wrote what**
- Kevin: the 5 design decisions, the helper extraction and row guard, `tiny_model`, `sample_requests`, the pinned rows and their expectations, the test body and assertions, the mutation check run.
- Claude: test scaffold (fixtures, synthetic layout, `to_raw_trips`, real-case skips), the dtype fix in the scaffold, the CI workflow, the archify candidate and its placement pass, reviews, PROGRESS edits (including correcting its own twin-collapse claim).
- Kevin also: the archify install choice (global), the reroute proposal, keeping v2.

**Lessons**
- A parity check is only as good as its knowledge of which code answered: the 2-day-old `api` container held port 8000 with the pre-refactor handler; the bind error stopped a check that would have passed against old code.
- A test never seen failing is a hypothesis: one-line mutation (`>` to `>=`) proved the pinned rows bite.
- A row guard belongs after the step that can drop rows, next to the position-sensitive operation, not on its inputs.
- Hand-built fixtures must copy the production schema, quirks included (the scaffold's int64 zone id hid the real int32).
- Explaining the code for the diagram is a review: tracing `fetch_features` showed the twin-collapse note logged earlier the same day was unsupported (Feast never sees twins on that path).
- Tooling on WSL: archify's atomic receipt writes fail on `/mnt/d` (drvfs); finalize runs on the Linux filesystem and the HTML is copied in. Browser checks need a Linux Chromium (Playwright's, in `~/.cache/ms-playwright`; set `ARCHIFY_CHROME`), not the Windows `.exe`.

**Open**
- The `api` image is stale (pre-refactor): `docker compose build api` before the next `make up` / `make loadtest`.
- `hour_of_week` int32 vs int64 merge warning still open (now reproduced in the synthetic case too).
- NumPy "generic unit" timedelta deprecation warnings (about 100 per test run) from pandas 2.3.3 + NumPy 2.5.
- Earlier opens from 2026-12-03 still stand (logging, Redis-loaded-to-T startup check, `~/.aws` mount).

**Next step**
- Sunday: README with `docs/architecture.png` at the top and the latency table (box 4), demo GIF (`make demo`), publish, post. Before any new `make loadtest`: `docker compose build api` (stale image).

<!-- /checkpoint adds a new entry here, newest first -->

### 2026-12-03: Fri block (FastAPI `/predict`, parity check, k6), worked 2026-11-28 to 2026-12-03

**Done**
- [service/app.py](../../service/app.py): lifespan resolves `nyc-taxi-duration-lgbm-feast@serving` to a version once (v3), loads it and the `FeatureStore`; replay window [T, T+15 min) (422 outside); one `get_online_features` call for both entities; `expire_stale` -> `impute` -> week 1 `features.fn` -> predict in `model.feature_name_` order. Response returns the 3 Feast values for comparison. Checked: 13:59:59 -> 422, 14:00 / 14:14:59 -> 200, 14:15 -> 422; expired zone 22 and keyless zone 103 -> count 0, duration null.
- `FutureFeatureError` in [impute.py](../../src/feature_store_realtime/impute.py), with -1 and 0 minute cases in [test_impute.py](../../tests/test_impute.py). Suite: 12 passed, lint clean.
- Feature views to Float64; [scripts/parity_check.py](../../scripts/parity_check.py) (busy, expired and keyless zone, offline path vs live API): identical features and predictions (12.600736673813165, 19.044506972576002 twice).
- Week 1 as a git dependency pinned to `6b64ea2` ([pyproject.toml](../../pyproject.toml)). Week 1 commit `6b64ea2` (pushed to its `main`): `schemas/` in the package; pandas range widened to `>=2.2` so week 2 (Feast 0.67 needs pandas<3) can install it, while week 1's own lock stays on 3.0.6 (the version that trained `@champion` v2). Earlier uncommitted state had silently downgraded week 1 to 2.3.3.
- Docker: [Dockerfile](../../Dockerfile) (uv, 2 workers), [.dockerignore](../../.dockerignore), `api` service in [docker-compose.yml](../../docker-compose.yml) (MLflow at `host.docker.internal:5000`, Redis `redis:6379`, `data/` read-only). `feature_store.yaml` reads `${REDIS_CONNECTION_STRING}`. Week 1 compose: `--allowed-hosts` (MLflow 3 answered 403 "Invalid Host header" to `host.docker.internal`).
- Makefile: `snapshot` (flush + materialize to T), `serve`, `up` (Redis + API), `loadtest` ([loadtest/predict.js](../../loadtest/predict.js), k6 inside the compose network; `BASE_URL=...` for the host).

**Latency (50 rps, 60 s, random zones in the replay window)**

| Run | Workers | Power | p50 | p95 | p99 | Errors |
| --- | --- | --- | --- | --- | --- | --- |
| Host `make serve`, warm | 1 | not recorded | 11.3 ms | 14.5 ms | 89 ms | 0% |
| Container, through Docker Desktop's forwarded port | 1 | not recorded | 13.7 ms | 105.3 ms | 323 ms | 0% |
| Container, k6 inside the compose network | 1 | not recorded | 13.4 ms | 19.0 ms | 218 ms | 0% |
| Container, k6 inside the compose network | 1 | battery | 1.4 s | 3.1 s | 3.6 s | 0% |
| **Container, k6 inside the compose network** | **2** | **plugged** | **13.3 ms** | **27.4 ms** | 229 ms | **0%** |

README note: port forwarding (WSL -> Docker Desktop) adds an erratic tail and is not measured by `make loadtest`; one worker is CPU-bound at about 18 ms per request (API at about 90% of one core at 50 rps), so capacity is roughly 55 to 75 rps per worker depending on CPU speed.

**Who wrote what**
- Kevin: the `/predict` handler, `FutureFeatureError` and its tests, the `Literal` schema, the Float64 views, the replay contract (A3), reuse of `features.fn` (B), `def` handler (C), FutureFeatureError -> 500, the pandas-range option (ii), the 2-worker option, the week 1 commit and its amend.
- Claude: service scaffold (lifespan, schemas, `parse_snapshot_ts`), Makefile targets, `.env.example`, k6 script, Dockerfile, `.dockerignore`, compose `api` service, `feature_store.yaml` env var, week 1 `pyproject.toml` range and `--allowed-hosts`, the git dependency, `parity_check.py`, probes (handler edge cases, Redis write rule, CPU breakdown), PROGRESS edits.

**Lessons**
- The online store has no "as of": replay needs Redis loaded to T and a request window around T. The negative-age raise catches only half of it; the window bound catches the rest.
- A load test measures the whole machine: Docker Desktop's port forwarding and battery mode each moved p95 more than the code did (freeing 2.4 GB of memory did not help, so memory was ruled out). Record the conditions with the number.
- The threadpool gives concurrency, not parallelism: a CPU-bound Python handler scales with processes. At 65% load a slowdown of a third pushed the queue over the edge (p50 13 ms -> 1.4 s).
- Loading the model in the lifespan removes the registry from the request path: the API kept serving with week 1's stack stopped.
- A dependency range is not a lock: loosening the range alone did not undo the earlier pandas downgrade (uv keeps a locked version that still fits).
- Expired SSO token, third time (week 1 carry-over): 500s from the artifact proxy, here as a container that exits at startup.

**Open**
- Commit week 2 (all files above, `uv.lock`, PROGRESS) and week 1's `docker-compose.yml` (`--allowed-hosts`; a stack change, so the pinned hash stays).
- Importing week 1 (Prefect) seems to replace the logging setup: uvicorn's INFO and access lines disappear, on the host and in the container. Not verified in code.
- No startup check that Redis was loaded to T: loaded too early, every zone expires and `/predict` returns 200 with count 0. Loaded past T gives a 500 (caught).
- `hour_of_week` int32 vs int64 merge warning in `get_historical_features`.
- Commands outside `make` need `export REDIS_CONNECTION_STRING=localhost:6379` (Feast leaves an unset `${VAR}` literal).
- NumPy `timedelta` deprecation warnings come from pandas 2.3.3 + NumPy 2.5 (gone in week 1 on pandas 3).
- `parse_snapshot_ts('')` reports "must carry a timezone"; a clearer message for an empty value.
- From Thursday: `localize()` NaT handling; unit tests for the aggregates job, `paired_error_stats` and `score_champion`. Week 1: the next `dvc repro` re-runs training once.
- `~/.aws` mount: decide (see Stretch ideas).

**Next step**
- Saturday: skew test `tests/test_skew.py`. Start from `scripts/parity_check.py`: 1,000 sampled rows, offline (`get_historical_features` + merge-back + `impute`) vs online (`get_online_features` + `expire_stale` + `impute`), exact equality now that the views are Float64, NaN == None. First decide the design: Redis holds one snapshot, so the 1,000 rows must all have as_of in [T, T+15) (sample zones and seconds, not trips across the quarter) or the test loads several snapshots. Then CI: GitHub Actions has no `data/` and no Redis, so it needs a Redis service container and hand-built Parquet, like `tests/test_training_set.py`. Then the archify diagram.

### 2026-11-26: Thu block (retrain on `get_historical_features`, MAE comparison)

**Done**
- Entity dataframe, chunked retrieval (`CHUNK_SIZE` 1,000), shared `localize` and `impute`, `assemble_training_set`; 10 tests pass (causal oracle, row preservation, impute edge cases).
- `jobs/retrain.py`: Feast model vs 7-feature control vs week 1 `@champion` on the same sampled rows; paired error statistics; February holdout; separate registry entry; promotion gate.
- Results and reading in "Feature design decisions" above. Registry: week 1's entry untouched (20 versions, `@champion` = v2); Feast entry has v1 to v3, no alias confirmed yet.
- Week 1 packaging fixed (option a): `schemas/` moved to `src/taxi/schemas/` in `mlops-reproducible-pipeline` (not committed there); week 2 imports and tests need no `PYTHONPATH` (details in the carry-over section).
- First commits pushed to `origin/main` (repo-local noreply identity, `Co-Authored-By` trailer): `64fb43b` scaffold ([Makefile](../../Makefile), [docker-compose.yml](../../docker-compose.yml), [pyproject.toml](../../pyproject.toml)), `62601ab` [feature_repo/](../../feature_repo/) and [jobs/compute_aggregates.py](../../jobs/compute_aggregates.py), `ff8408e` [jobs/build_training_set.py](../../jobs/build_training_set.py), [jobs/retrain.py](../../jobs/retrain.py), [tests/](../../tests/), `373901f` docs and notebook, `8c54363` materialize. Runs from now on carry a real `lineage.git_commit` tag.
- Done-when box 1 ticked (see top).

**Who wrote what**
- Kevin: `localize`, `impute`/`expire_stale`, `fetch_features`, `assemble_training_set`, tests, `_stratified_sample`, `sample_trips`, `score_champion`, `decide_promotion`, `paired_error_stats`, `feb_holdout`, the registry decision (own entry, option A).
- Claude: scaffolds, `params.yaml` copy, the `"split"` key fix in `feb_holdout` and the wiring in `main()`, the week 1 `schemas` move (at Kevin's request), probes, review, PROGRESS edits.
- Kevin also: the registry decisions (own entry; option A with a `serving` alias), the packaging choice (move into the package), the commit split and push.

**Lessons**
- Feast silently drops expired rows and collapses twin entity rows; a merge-back with row-count and uniqueness checks was the only visible defence. Same family as week 1's silent corruption.
- Expired SSO token again surfaced as 500s from MLflow's artifact endpoint (week 1 carry-over). Run the decisive local experiments before the S3 step.
- A pilot on a small sample can show a sign that flips at 3x the data; pair the errors and read the SE before concluding.

**Open**
- Set the `serving` alias on v3 (command given, output not confirmed); the API loads it. Verify with `get_model_version_by_alias('nyc-taxi-duration-lgbm-feast', 'serving')`.
- Week 1 repo: commit the `schemas` move; first read its `uv.lock` diff (about 2,000 lines removed, mostly from narrowing Python to below 3.13, not checked) and decide whether `uv.lock`/`pyproject.toml` edits go in the same commit. `dvc repro` there re-runs once.
- Decide whether `.claude/agent-memory/` stays out of the public repo.
- `localize()` NaT handling; `pd.to_numeric` before `fillna` in `impute`.
- Unit tests for the aggregates job (hand-computed answers); toy tests for `paired_error_stats` and `score_champion`.
- Dtypes Float32 vs float64 for the skew test (Saturday).

**Next step**
- Friday: FastAPI `/predict` ([service/app.py](../../service/app.py), to create). First: confirm `serving` -> v3 (command above), then agree the design before code: lifespan loads `models:/nyc-taxi-duration-lgbm-feast@serving` and the `FeatureStore` once; request takes zone id (validated 1 to 265), pickup time as the as-of time (replay), and the 7 week 1 inputs; features come from `get_online_features` through the shared `impute`/`expire_stale` helper. Run `make materialize` first so Redis is loaded.

### 2026-11-03: Wed block done (scaffold, aggregates job, Feast definitions, apply, materialize, TTL probes)

**Done**
- Scaffold: `feature_repo/feature_store.yaml`, `jobs/`, `Makefile`, `.gitignore`, pytest `pythonpath`; `.env.example` corrected (model name, MinIO line removed).
- `jobs/compute_aggregates.py` (Kevin): 15-minute stamps, 1-hour trailing windows, window-END stamps, pickup-time counts and dropoff-time durations, DST `shift_forward`, date bounds, baseline = total distance / total hours with a per-trip outlier rule. Full data: 45 s, 962,605 zone rows, 168 baseline rows, 8 of 8 random rows match a brute-force recount.
- `feature_repo/entities.py`, `features.py` (Kevin): `feast apply` clean. `make materialize` loads 430 keys into Redis in 16 s.
- Probes: offline TTL is inclusive at 15 min and drops expired entity rows; online ignores TTL (see the decisions section).

**Who wrote what**
- Kevin: all aggregation logic, entities and feature views, the date and outlier rules, decision A.
- Claude: scaffold, brute-force check and TTL/online probe scripts (scratchpad, not in the repo), review, PROGRESS edits.

**Lessons**
- Offline and online disagree about TTL; the row count (requested vs returned) was the only visible symptom. Same family as week 1's silent corruption.
- `Entity(value_type=...)` takes `feast.value_type.ValueType`; `Field(dtype=...)` takes `feast.types`.
- Raw TLC files hold impossible dates (2003, 2009) and distances; week 1's gate does not check either.

**Open**
- Dtypes (Float32/Int32 views vs float64/int64 job) before the skew test.
- Unit tests for the aggregates (toy frame, hand-computed answers) not written yet.
- Registry name or alias for the retrained model (Thursday).

**Next step**
- Thursday: retrain on `get_historical_features`: entity dataframe from the trips, left-merge back, shared impute + freshness helper, a test that asserts feature timestamps <= event timestamps and output rows == input rows; compare MAE on March against 5.4802 (and the Feb-only control run).

### 2026-11-02: Mon block done (week 1 baseline, carry-over, Feast quickstart, point-in-time joins)

**Done**
- Baseline from the live registry: `@champion` v2, MAE 5.4802 (challenger must reach MAE below 5.4254). Plan switched from RMSE to MAE; MinIO references removed (S3 since week 1).
- Carry-over written. Registry's 20 versions kept as lineage evidence. `~/.aws` mount fix skipped and parked.
- Feast quickstart run in `/tmp/feast-scratch` (outside the repo): `feast apply`, `materialize-incremental`, `get_online_features`, `get_historical_features`.
- Point-in-time join understood: latest feature row with `feature_timestamp <= event_timestamp`; the 12:30 request returned the 12:00 row, as predicted. Online store returns the latest materialized row.

**Who wrote what**
- Kevin: the metric and MinIO decisions, the carry-over choices, the 12:30 prediction, the leakage paragraph, the first feature table.
- Claude: PROGRESS/plan/CLAUDE/SETUP/compose edits, the registry query, the quickstart commands.

**Lessons**
- Quickstart output of `materialize-incremental` shows no row counts; check with `get_online_features`.
- The feature timestamp means "known from this moment". A rolling aggregate must be stamped with its window end, or a correct join still leaks.
- `glob('*.parquet')[0]` is not deterministic; name the file.

**Open (Tuesday's design)**
- Mean duration: assign trips to windows by dropoff time, not pickup time. Trip count: pickup or dropoff?
- TTL = max staleness, not the window length. Pick the stamp cadence first.
- Baseline timestamp: a Feb 1 stamp gives January training rows null; an earlier stamp puts January trips in their own baseline. Choose the training range accordingly.
- Hour-of-week timezone: TLC times are NYC local, our timestamps are UTC. Same derivation in the job and the API.
- Entities need an explicit `value_type`.
- Thursday: registry name or alias for the retrained model.

**Next step**
- Tuesday: finalize the feature table above (timestamps, TTL, null handling), then Wednesday's aggregates job and Feast definitions.
