import csv
import json
import os
import threading
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from loguru import logger
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model_latest.joblib"
SCHEMA_PATH = ARTIFACTS_DIR / "train_schema.json"
FEEDBACK_DATA_PATH = Path(
    os.getenv(
        "RETRAIN_DATA_PATH",
        str(PROJECT_ROOT / "data" / "feedback" / "labeled.csv"),
    )
)
if not FEEDBACK_DATA_PATH.is_absolute():
    FEEDBACK_DATA_PATH = PROJECT_ROOT / FEEDBACK_DATA_PATH

LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

logger.add(
    LOGS_DIR / "api.log",
    serialize=True,
    level="INFO",
)

# Loaded artifacts. The model and schema are reloaded automatically whenever
# the production artifact files change, so promoted retrained models require
# no API restart.
model = None
schema = {}
FEATURES = []
_loaded_signature = None
_model_lock = threading.RLock()
_feedback_lock = threading.Lock()


def _artifact_signature():
    try:
        model_stat = Path(MODEL_PATH).stat()
    except OSError:
        return None

    try:
        schema_stat = Path(SCHEMA_PATH).stat()
        schema_signature = (
            schema_stat.st_ino,
            schema_stat.st_mtime_ns,
            schema_stat.st_size,
        )
    except OSError:
        schema_signature = None

    return (
        model_stat.st_ino,
        model_stat.st_mtime_ns,
        model_stat.st_size,
        schema_signature,
    )


def _load_if_changed(force: bool = False) -> bool:
    global model, schema, FEATURES, _loaded_signature

    signature = _artifact_signature()
    if signature is None:
        if model is None:
            return False
        # Keep a manually injected model (useful in tests) when no files exist.
        return True

    with _model_lock:
        if not force and signature == _loaded_signature and model is not None:
            return True

        try:
            loaded_model = joblib.load(MODEL_PATH)
            with open(SCHEMA_PATH, encoding="utf-8") as f:
                loaded_schema = json.load(f)
            loaded_features = list(loaded_schema["all_features"])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            logger.error({"event": "model_load_failed", "error": str(exc)})
            return model is not None

        model = loaded_model
        schema = loaded_schema
        FEATURES = loaded_features
        _loaded_signature = signature
        logger.info(
            {
                "event": "model_loaded",
                "features": len(FEATURES),
            }
        )
        return True


def _normalize_label(value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return int(value)
        raise ValueError("Churn label must be binary (0/1, true/false, yes/no).")

    text = str(value).strip().lower()
    mapping = {
        "0": 0,
        "no": 0,
        "false": 0,
        "1": 1,
        "yes": 1,
        "true": 1,
    }
    if text not in mapping:
        raise ValueError("Churn label must be binary (0/1, true/false, yes/no).")
    return mapping[text]


def append_labeled_feedback(features: dict, label: int):
    target_col = schema.get("target", "Churn")
    feature_names = list(FEATURES)
    feedback_path = Path(FEEDBACK_DATA_PATH)
    feedback_path.parent.mkdir(parents=True, exist_ok=True)

    with _feedback_lock:
        file_exists = feedback_path.exists() and feedback_path.stat().st_size > 0
        with open(feedback_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=feature_names + [target_col],
                extrasaction="ignore",
            )
            if not file_exists:
                writer.writeheader()
            row = {feature: features[feature] for feature in feature_names}
            row[target_col] = label
            writer.writerow(row)

    return feedback_path


# Try loading artifacts at startup, but keep the service importable so /health
# can report that the model is unavailable.
_load_if_changed(force=True)

# App
app = FastAPI(title="Churn Prediction API")

# Prometheus metrics
REQUEST_COUNT = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
)

REQUEST_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latency of prediction requests",
)


# Schemas
class PredictionRequest(BaseModel):
    features: dict


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int


class FeedbackRequest(BaseModel):
    features: dict
    churn: bool | int | float | str


# Endpoints
@app.get("/health")
def health():
    loaded = _load_if_changed()
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    start_time = time.time()
    REQUEST_COUNT.inc()

    if not _load_if_changed():
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Run training first.",
        )

    with _model_lock:
        current_model = model
        current_features = list(FEATURES)

    # validate features
    missing = set(current_features) - set(request.features.keys())
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}",
        )

    df = pd.DataFrame(
        [{feature: request.features[feature] for feature in current_features}]
    )

    proba = current_model.predict_proba(df)[0, 1]
    prediction = int(proba >= 0.5)

    logger.info({
        "event": "prediction",
        "features": request.features,
        "probability": float(proba),
        "prediction": prediction,
    })

    REQUEST_LATENCY.observe(time.time() - start_time)

    return PredictionResponse(
        churn_probability=float(proba),
        churn_prediction=prediction,
    )


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    """Record a later-observed churn label for drift-triggered retraining."""
    if not _load_if_changed():
        raise HTTPException(
            status_code=503,
            detail="Schema is not available. Run training first.",
        )

    with _model_lock:
        current_features = list(FEATURES)

    missing = set(current_features) - set(request.features.keys())
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}",
        )

    try:
        label = _normalize_label(request.churn)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    path = append_labeled_feedback(request.features, label)
    return {
        "status": "recorded",
        "label": label,
        "feedback_file": str(path),
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
