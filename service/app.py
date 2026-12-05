"""FastAPI /predict: online Feast features + the `serving` model. Replay only, around one Redis snapshot.

`make snapshot` loads Redis as of SNAPSHOT_TS (= T); `make serve` starts the API with the same T.
Needs week 1's MLflow stack up (the model artifacts are downloaded once, at startup).
"""

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import mlflow
import mlflow.lightgbm
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from feast import FeatureStore
from lightgbm import LGBMRegressor
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime
from taxi.features import features as week1_features

from feature_store_realtime.entity_df import localize
from feature_store_realtime.impute import (
    ZONE_TTL,
    FutureFeatureError,
    expire_stale,
    impute,
)
from jobs.build_training_set import FEATURE_REFS

logger = logging.getLogger(__name__)

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.environ.get("MODEL_NAME", "nyc-taxi-duration-lgbm-feast")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "serving")
FEAST_REPO = os.environ.get("FEAST_REPO", "feature_repo")
# The baseline view is stamped here: an earlier snapshot would serve a baseline from the future.
BASELINE_STAMP = pd.Timestamp("2024-02-01", tz="UTC")


@dataclass(frozen=True)
class AppState:
    model: LGBMRegressor
    model_version: str
    store: FeatureStore
    # T, tz-aware UTC. Valid replay: T <= as_of < T + ZONE_TTL
    snapshot_ts: pd.Timestamp


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pickup_zone_id: int = Field(ge=1, le=265)
    dropoff_zone_id: int = Field(ge=1, le=265)
    # NYC wall-clock time, as in the TLC files. Also the as-of time.
    pickup_datetime: NaiveDatetime
    vendor_id: Literal[1, 2, 6]
    ratecode_id: Literal[1, 2, 3, 4, 5, 6, 99] | None = None
    passenger_count: int | None = Field(default=None, ge=0, le=127)  # Int8 in week 1


class PredictResponse(BaseModel):
    duration_min: float
    model_version: str
    # The Feast values the model saw, so they can be compared with the offline path.
    trip_count: int
    mean_duration: float | None  # NaN is not valid JSON: send null
    baseline_mean_speed: float


def parse_snapshot_ts(text: str) -> pd.Timestamp:
    """Fail at startup, not per request, if T cannot be a valid snapshot."""
    ts = pd.Timestamp(text)
    if ts.tzinfo is None:
        raise ValueError(f"SNAPSHOT_TS must carry a timezone (e.g. ...Z), got {text!r}")
    ts = ts.tz_convert("UTC")
    if ts != ts.floor(ZONE_TTL):
        raise ValueError(f"SNAPSHOT_TS must sit on a 15-minute stamp, got {text!r}")
    if ts < BASELINE_STAMP:
        raise ValueError(f"SNAPSHOT_TS is before the baseline stamp {BASELINE_STAMP}")
    return ts


def load_state() -> AppState:
    snapshot_ts = parse_snapshot_ts(os.environ["SNAPSHOT_TS"])
    mlflow.set_tracking_uri(TRACKING_URI)
    # Resolve the alias once, then load that exact version: the reported version cannot drift from the model.
    version = str(
        MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    )
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}/{version}")
    store = FeatureStore(repo_path=FEAST_REPO)
    logger.info("Loaded %s v%s, snapshot %s", MODEL_NAME, version, snapshot_ts)
    return AppState(model, version, store, snapshot_ts)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.deps = load_state()
    yield


app = FastAPI(title="taxi-duration", lifespan=lifespan)


@app.post("/predict")
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    deps: AppState = request.app.state.deps

    # 1. Localize naive NYC wall-clock time -> (UTC as_of, hour_of_week)
    pickup_series = pd.Series([pd.Timestamp(body.pickup_datetime)])
    as_of_series, how_series = localize(pickup_series)
    as_of = as_of_series.iloc[0]

    # 2. Reject replay requests outside [T, T + ZONE_TTL)
    window_end = deps.snapshot_ts + ZONE_TTL
    if not (deps.snapshot_ts <= as_of < window_end):
        raise HTTPException(
            status_code=422,
            detail=(
                f"pickup_datetime ({as_of.isoformat()}) is outside active snapshot window "
                f"[{deps.snapshot_ts.isoformat()}, {window_end.isoformat()})."
            ),
        )

    # 3-4. Fetch online features, enforce TTL freshness, and impute
    entity_df = pd.DataFrame(
        {
            "PULocationID": [body.pickup_zone_id],
            "hour_of_week": [int(how_series.iloc[0])],
            "as_of": as_of_series,
        }
    )
    try:
        imputed_df = online_features(deps.store, entity_df)
    except FutureFeatureError as exc:
        logger.error(
            "Online store holds future features relative to %s: %s", as_of, exc
        )
        raise HTTPException(
            status_code=500,
            detail="Online store state is ahead of configured SNAPSHOT_TS.",
        ) from exc

    # 5-6. Build Week 1 inputs, align columns to model.feature_name_, and predict
    raw_trip = pd.DataFrame(
        {
            "tpep_pickup_datetime": pickup_series,
            "duration_min": pd.Series([1.0], dtype="float64"),
            "PULocationID": pd.Series([body.pickup_zone_id], dtype="int64"),
            "DOLocationID": pd.Series([body.dropoff_zone_id], dtype="int64"),
            "VendorID": pd.Series([body.vendor_id], dtype="int64"),
            "RatecodeID": pd.Series([body.ratecode_id], dtype="Int64"),
            "passenger_count": pd.Series([body.passenger_count], dtype="Int8"),
        }
    )
    X = model_input(raw_trip, imputed_df, deps.model.feature_name_)
    prediction = float(deps.model.predict(X)[0])

    trip_count = int(imputed_df["trip_count"].iloc[0])
    mean_duration_val = imputed_df["mean_duration"].iloc[0]
    baseline_speed = float(imputed_df["baseline_mean_speed"].iloc[0])

    return PredictResponse(
        duration_min=prediction,
        model_version=deps.model_version,
        trip_count=trip_count,
        mean_duration=None if pd.isna(mean_duration_val) else float(mean_duration_val),
        baseline_mean_speed=baseline_speed,
    )


def online_features(store: FeatureStore, entity_df: pd.DataFrame) -> pd.DataFrame:
    """Fetch online features from Redis for entity_df (PULocationID, hour_of_week, as_of),
    then enforce TTL freshness (`expire_stale`) and shared imputation (`impute`).
    """
    entity_rows = [
        {
            "PULocationID": int(zone),
            "hour_of_week": int(how),
        }
        for zone, how in zip(
            entity_df["PULocationID"], entity_df["hour_of_week"], strict=True
        )
    ]
    online_raw = store.get_online_features(
        features=FEATURE_REFS,
        entity_rows=entity_rows,
    ).to_dict(include_event_timestamps=True)

    feast_df = pd.DataFrame(
        {
            "trip_count": pd.Series(online_raw["trip_count"], dtype="object"),
            "mean_duration": pd.Series(online_raw["mean_duration"], dtype="object"),
            "baseline_mean_speed": pd.Series(
                online_raw["baseline_mean_speed"], dtype="object"
            ),
        }
    )
    feature_ts = pd.to_datetime(
        pd.Series(online_raw["trip_count__ts"]), unit="s", utc=True
    )
    as_of_series = pd.to_datetime(entity_df["as_of"], utc=True).reset_index(drop=True)

    fresh_df = expire_stale(feast_df, feature_ts, as_of_series)
    return impute(fresh_df)


def model_input(
    raw_trip_df: pd.DataFrame,
    feast_df: pd.DataFrame,
    feature_names: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Build Week 1's 7 features via `features.fn`, combine with `feast_df`, and order columns."""
    week1_df = week1_features.fn(raw_trip_df).drop(
        columns=["tpep_pickup_datetime", "duration_min"]
    )
    if len(week1_df) != len(feast_df):
        raise ValueError(
            f"Row count mismatch between week1_df ({len(week1_df)}) and feast_df ({len(feast_df)})."
        )

    full_features = pd.concat(
        [week1_df.reset_index(drop=True), feast_df.reset_index(drop=True)],
        axis=1,
    )
    return full_features[list(feature_names)]
