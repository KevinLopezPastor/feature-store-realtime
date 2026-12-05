"""Send the same three requests through the offline path and the running API, and print them side by side.

Needs week 1's MLflow, Redis loaded by `make snapshot`, and `make serve` running. From the repo root:
    uv run python -m scripts.parity_check
"""

import json
import urllib.error
import urllib.request

import mlflow
import mlflow.lightgbm
import pandas as pd
from feast import FeatureStore
from taxi.features import features

from jobs.build_training_set import (
    assemble_training_set,
    build_entity_df,
    fetch_features,
)

ZONES = [237, 22, 103]  # busy, expired at 14:05, no Redis key
WHEN = "2024-03-15T14:05:00"
COLS = ["trip_count", "mean_duration", "baseline_mean_speed"]

raw = pd.DataFrame(
    {
        "tpep_pickup_datetime": pd.to_datetime([WHEN] * len(ZONES)),
        "duration_min": 1.0,  # dummy target
        "PULocationID": ZONES,
        "DOLocationID": 161,
        "VendorID": 2,
        "RatecodeID": 1,
        "passenger_count": 1,
    }
)
trips = features.fn(raw)
offline = assemble_training_set(
    trips, fetch_features(FeatureStore("feature_repo"), build_entity_df(trips))
)

mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.lightgbm.load_model("models:/nyc-taxi-duration-lgbm-feast/3")
offline["duration_min_pred"] = model.predict(offline[list(model.feature_name_)])

for i, zone in enumerate(ZONES):
    body = {
        "pickup_zone_id": zone,
        "dropoff_zone_id": 161,
        "pickup_datetime": WHEN,
        "vendor_id": 2,
        "ratecode_id": 1,
        "passenger_count": 1,
    }
    request = urllib.request.Request(
        "http://localhost:8000/predict",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    try:
        online = json.load(urllib.request.urlopen(request, timeout=10))
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"zone {zone}: HTTP {exc.code} {exc.read().decode()}") from exc

    print(f"\nzone {zone}")
    for col in [*COLS, "duration_min_pred"]:
        key = "duration_min" if col == "duration_min_pred" else col
        print(f"  {col:20s} offline={offline[col].iloc[i]!r:28} online={online[key]!r}")
