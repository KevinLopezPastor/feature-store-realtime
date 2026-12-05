"""Training/serving skew test: the offline path and the online path must give identical model inputs.

Offline = what training sees: week 1 `features.fn` -> `build_entity_df` -> `fetch_features`
(point-in-time join) -> `assemble_training_set` (merge-back + `impute`).
Online = what `/predict` sees: `online_features` (Redis + `expire_stale` + `impute`) -> `model_input`.

Redis holds ONE snapshot T (latest row per key <= T), so every request has as_of in [T, T + 15 min),
the same replay window the API enforces (decision A3 in docs/plan/PROGRESS.md).

Needs Redis: `make up` locally (the test uses db 1, so the API's snapshot in db 0 is left alone),
a service container in CI. Override with REDIS_SKEW_CONNECTION_STRING.
"""

import importlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import redis
from feast import FeatureStore
from lightgbm import LGBMRegressor
from taxi.features import features as week1_features

from feature_store_realtime.entity_df import LOCAL_TZ
from jobs.build_training_set import (
    assemble_training_set,
    build_entity_df,
    fetch_features,
)
from service.app import (
    model_input,
    online_features,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_FEATURES = REPO_ROOT / "data" / "features"
REDIS_SKEW = os.environ.get("REDIS_SKEW_CONNECTION_STRING", "localhost:6379,db=1")

T = pd.Timestamp("2024-03-15T18:00:00Z")  # same as the Makefile's SNAPSHOT default
N_REQUESTS = 1_000
SEED = 20241215

# Synthetic zone layout (zones 1 to 265). Each group exercises one branch of the freshness logic.
BUSY = range(1, 91)  # rows every 15 min up to and including T
BUSY_NO_DURATION = range(91, 101)  # row at T with trip_count but null mean_duration
BOUNDARY = range(
    101, 151
)  # last row at T - 15 min: fresh at as_of = T, expired at T + 1 s
STALE = range(151, 201)  # last row at T - 30 min: expired for the whole window
# 201 to 265: keyless, no rows at all


def _redis_client(connection_string: str) -> redis.Redis:
    host_port, *params = connection_string.split(",")
    host, port = host_port.split(":")
    kwargs = dict(p.split("=", 1) for p in params)
    return redis.Redis(host=host, port=int(port), db=int(kwargs.get("db", 0)))


def _synthetic_parquet(features_dir: Path) -> None:
    """Zone stats per the layout above (dtypes as the aggregates job writes them: PULocationID int32, hour_of_week int64) + 168 baseline hours."""
    rng = np.random.default_rng(SEED)
    stamps = pd.date_range(T - pd.Timedelta(hours=2), T, freq="15min")
    rows = []
    for zone in range(1, 201):
        if zone in BUSY or zone in BUSY_NO_DURATION:
            last = T
        elif zone in BOUNDARY:
            last = T - pd.Timedelta(minutes=15)
        else:
            last = T - pd.Timedelta(minutes=30)
        for stamp in stamps[stamps <= last]:
            no_duration = zone in BUSY_NO_DURATION and stamp == T
            rows.append(
                {
                    "PULocationID": zone,
                    "window_end": stamp,
                    "trip_count": int(rng.integers(1, 400)),
                    # full-precision float64 on purpose: a float32 round trip anywhere would show up here
                    "mean_duration": np.nan if no_duration else rng.uniform(2, 60),
                }
            )
    zone_df = pd.DataFrame(rows).astype(
        {"PULocationID": "int32", "trip_count": "int64"}
    )
    zone_df.to_parquet(features_dir / "zone_stats.parquet", index=False)

    baseline_df = pd.DataFrame(
        {
            "hour_of_week": np.arange(168, dtype="int64"),
            "window_end": pd.Timestamp("2024-02-01T00:00:00Z"),
            "baseline_mean_speed": rng.uniform(9, 26, size=168),
        }
    )
    baseline_df.to_parquet(features_dir / "hour_of_week_baseline.parquet", index=False)


@pytest.fixture
def synthetic_case(tmp_path, monkeypatch):
    """Temp FeatureStore on synthetic Parquet with Redis (db 1) materialized to T."""
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    _synthetic_parquet(features_dir)

    monkeypatch.setenv("FEATURES_DIR", str(features_dir))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "feature_repo"))
    import entities
    import features

    importlib.reload(entities)
    importlib.reload(features)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "feature_store.yaml").write_text(
        "project: skew_test\n"
        f"registry: {repo_dir / 'registry.db'}\n"
        "provider: local\n"
        "offline_store:\n"
        "  type: file\n"
        "online_store:\n"
        "  type: redis\n"
        f"  connection_string: '{REDIS_SKEW}'\n"
        "entity_key_serialization_version: 3\n"
    )

    client = _redis_client(REDIS_SKEW)
    client.flushdb()  # Redis skips writes not newer than what it holds (see `make snapshot`)

    fs = FeatureStore(repo_path=str(repo_dir))
    fs.apply(
        [
            entities.pickup_zone,
            entities.hour_of_week,
            features.zone_stats_view,
            features.hour_of_week_baseline_view,
        ]
    )
    fs.materialize(start_date=pd.Timestamp("2024-01-01T00:00:00Z"), end_date=T)

    pinned = [
        (1, 0),  # BUSY at T (fresh, age=0)
        (2, 0),  # BUSY at T (shares second 0 with zone 1 -> baseline twin check)
        (91, 0),  # BUSY_NO_DURATION at T (trip_count > 0, mean_duration = NaN)
        (101, 0),  # BOUNDARY at T (last stamp T-15m -> age=15m, kept)
        (101, 1),  # BOUNDARY at T+1s (last stamp T-15m -> age=15m+1s, expired)
        (151, 0),  # STALE at T (last stamp T-30m -> expired)
        (201, 0),  # KEYLESS at T (absent from Redis -> count=0, dur=NaN)
    ]
    yield fs, T, pinned
    client.flushdb()


@pytest.fixture
def real_case():
    """Real data/features against the snapshot already in Redis db 0 (`make snapshot`). Local only."""
    if not (REAL_FEATURES / "zone_stats.parquet").exists():
        pytest.skip("data/features not present (CI): synthetic case only")
    snapshot = os.environ.get("SNAPSHOT_TS")
    if not snapshot:
        pytest.skip(
            "SNAPSHOT_TS not set: run through `make test`, after `make snapshot`"
        )
    os.environ.setdefault("REDIS_CONNECTION_STRING", "localhost:6379")
    if _redis_client(os.environ["REDIS_CONNECTION_STRING"]).dbsize() == 0:
        pytest.skip("Redis db 0 is empty: run `make snapshot`")
    return (
        FeatureStore(repo_path=str(REPO_ROOT / "feature_repo")),
        pd.Timestamp(snapshot),
        [],
    )


@pytest.fixture
def tiny_model():
    """5-tree LightGBM with the serving model's column names and dtypes, no MLflow needed."""
    rng = np.random.default_rng(SEED)
    n_fit = 2_000

    trip_count = rng.integers(0, 300, size=n_fit)
    mean_duration = rng.uniform(4.0, 40.0, size=n_fit)
    baseline_mean_speed = rng.uniform(10.0, 25.0, size=n_fit)

    # Target depends on all 3 Feast features (using non-NaN mean_duration before masking)
    y_fit = (
        0.05 * trip_count
        + 0.5 * mean_duration
        - baseline_mean_speed
        + rng.normal(0.0, 0.5, size=n_fit)
    )

    # Inject ~20% NaN into mean_duration so LightGBM learns explicit missing-value split directions
    mean_duration_with_na = mean_duration.copy()
    mean_duration_with_na[rng.random(n_fit) < 0.2] = np.nan

    dummy_raw = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range(
                "2024-02-01 00:00:00", periods=n_fit, freq="1min"
            ),
            "duration_min": y_fit,
            "PULocationID": pd.Series(rng.integers(1, 266, size=n_fit), dtype="int64"),
            "DOLocationID": pd.Series(rng.integers(1, 266, size=n_fit), dtype="int64"),
            "VendorID": pd.Series(rng.choice([1, 2, 6], size=n_fit), dtype="int64"),
            "RatecodeID": pd.Series(rng.choice([1, 2, 3], size=n_fit), dtype="Int64"),
            "passenger_count": pd.Series(rng.integers(1, 5, size=n_fit), dtype="Int8"),
        }
    )
    week1_df = week1_features.fn(dummy_raw).drop(
        columns=["tpep_pickup_datetime", "duration_min"]
    )
    feast_df = pd.DataFrame(
        {
            "trip_count": pd.Series(trip_count, dtype="int64"),
            "mean_duration": pd.Series(mean_duration_with_na, dtype="float64"),
            "baseline_mean_speed": pd.Series(baseline_mean_speed, dtype="float64"),
        }
    )
    X_fit = pd.concat([week1_df, feast_df], axis=1)

    model = LGBMRegressor(
        n_estimators=5,
        max_depth=4,
        min_child_samples=5,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(X_fit, y_fit)

    gain = dict(zip(model.feature_name_, model.booster_.feature_importance("gain")))
    assert all(
        gain[c] > 0 for c in ["trip_count", "mean_duration", "baseline_mean_speed"]
    ), gain

    return model


def to_raw_trips(requests: pd.DataFrame) -> pd.DataFrame:
    """Requests -> week 1's raw trip columns (naive NYC wall clock), as `/predict` builds them.

    Fixed dummies for the non-Feast inputs: this test is about the Feast columns and how X is assembled.
    """
    n = len(requests)
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": requests["as_of"]
            .dt.tz_convert(LOCAL_TZ)
            .dt.tz_localize(None),
            "duration_min": pd.Series(
                [1.0] * n, dtype="float64"
            ),  # dummy target, dropped
            "PULocationID": requests["PULocationID"].astype("int64").to_numpy(),
            "DOLocationID": pd.Series([161] * n, dtype="int64"),
            "VendorID": pd.Series([2] * n, dtype="int64"),
            "RatecodeID": pd.Series([1] * n, dtype="Int64"),
            "passenger_count": pd.Series([1] * n, dtype="Int8"),
        }
    )


def sample_requests(
    t: pd.Timestamp, n: int, seed: int, pinned: list[tuple[int, int]]
) -> pd.DataFrame:
    """n distinct (PULocationID, as_of) pairs with as_of = t + offset, offset in [0, 900) s,
    zones 1 to 265, the pinned rows included. Columns: PULocationID (int), as_of (UTC).
    """
    rng = np.random.default_rng(seed)
    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for zone, offset in pinned:
        key = (int(zone), int(offset))
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    while len(pairs) < n:
        zone = int(rng.integers(1, 266))
        offset = int(rng.integers(0, 900))
        key = (zone, offset)
        if key not in seen:
            seen.add(key)
            pairs.append(key)

    zones = [z for z, _ in pairs]
    offsets = pd.to_timedelta([o for _, o in pairs], unit="s")
    return pd.DataFrame(
        {
            "PULocationID": pd.Series(zones, dtype="int64"),
            "as_of": t + offsets,
        }
    )


@pytest.mark.parametrize("case", ["synthetic_case", "real_case"])
def test_offline_equals_online(case, request, tiny_model):
    store, t, pinned = request.getfixturevalue(case)
    requests = sample_requests(t, N_REQUESTS, SEED, pinned)
    raw = to_raw_trips(requests)

    # Offline: the training path
    trips = week1_features.fn(raw)
    offline = assemble_training_set(
        trips, fetch_features(store, build_entity_df(trips))
    )
    x_offline = offline[list(tiny_model.feature_name_)]

    # Online: the /predict path
    entity_df = build_entity_df(trips).rename(columns={"event_timestamp": "as_of"})[
        ["PULocationID", "hour_of_week", "as_of"]
    ]
    feast_online = online_features(store, entity_df)
    x_online = model_input(raw, feast_online, tiny_model.feature_name_)

    assert len(x_online) == len(x_offline) == N_REQUESTS
    assert list(x_online.columns) == list(x_offline.columns)

    for col in x_offline.columns:
        assert x_online[col].dtype == x_offline[col].dtype, (
            f"Dtype mismatch on {col}: online={x_online[col].dtype} vs offline={x_offline[col].dtype}"
        )
        try:
            pd.testing.assert_series_equal(
                x_online[col].reset_index(drop=True),
                x_offline[col].reset_index(drop=True),
                check_exact=True,
            )
        except AssertionError as exc:
            s_on = x_online[col].reset_index(drop=True)
            s_off = x_offline[col].reset_index(drop=True)
            both_na = s_on.isna() & s_off.isna()
            diff_mask = ~both_na & (s_on != s_off)
            diff_preview = pd.DataFrame(
                {
                    "zone": requests.loc[diff_mask, "PULocationID"],
                    "as_of": requests.loc[diff_mask, "as_of"],
                    "online": s_on[diff_mask],
                    "offline": s_off[diff_mask],
                }
            ).head(10)
            raise AssertionError(
                f"Skew detected in column {col!r} ({diff_mask.sum()} differing rows):\n{diff_preview}"
            ) from exc

    preds_offline = tiny_model.predict(x_offline)
    preds_online = tiny_model.predict(x_online)
    np.testing.assert_array_equal(preds_online, preds_offline)
