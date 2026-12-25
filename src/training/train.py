import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

DATA_PATH = DATA_DIR / "raw" / "churn-bigml-80.csv"

MLRUNS_DIR = PROJECT_ROOT / "mlruns"

TARGET_COL = "Churn"

CATEGORICAL_FEATURES = [
    "State",
    "International plan",
    "Voice mail plan",
    "Area code",
]

# Files that make up the currently served model. They are promoted together
# only after the retraining guard accepts a candidate.
PRODUCTION_ARTIFACT_FILES = (
    "train_schema.json",
    "baseline_stats.json",
    "model_latest.joblib",
    "metrics.json",
)


def ensure_directories():
    """Create runtime directories used by training and serving."""
    for directory in (ARTIFACTS_DIR, REPORTS_DIR, LOGS_DIR, MLRUNS_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)


def encode_target(series: pd.Series) -> pd.Series:
    """Normalize common binary churn label representations to 0/1."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    def normalize(value):
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return int(value)
        text = str(value).strip().lower()
        mapping = {
            "yes": 1,
            "no": 0,
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
        }
        if text in mapping:
            return mapping[text]
        return np.nan

    return series.map(normalize)


def load_dataset(data_path: Path | str | None = None):
    """Load a labeled churn dataset and split it into features and target."""
    path = Path(data_path) if data_path is not None else Path(DATA_PATH)
    df = pd.read_csv(path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Dataset {path} is missing target column '{TARGET_COL}'.")

    missing_categorical = [
        column for column in CATEGORICAL_FEATURES if column not in df.columns
    ]
    if missing_categorical:
        raise ValueError(
            f"Dataset {path} is missing categorical features: {missing_categorical}"
        )

    df[TARGET_COL] = encode_target(df[TARGET_COL])
    if df[TARGET_COL].isna().any():
        raise ValueError("Target contains NaN after mapping. Check label encoding.")
    if not set(df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError("Target must contain binary labels only.")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    return X, y


def build_pipeline(numerical_features):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def _atomic_replace_bytes(destination: Path, write_fn):
    """Write a file next to its destination and atomically replace it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy(source: Path, destination: Path):
    _atomic_replace_bytes(destination, lambda tmp: shutil.copy2(source, tmp))


def _atomic_write_json(path: Path, payload):
    def writer(tmp: Path):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    _atomic_replace_bytes(path, writer)


def promote_artifacts(candidate_dir: Path | str, target_dir: Path | str | None = None):
    """Atomically promote an accepted candidate into the production artifacts directory."""
    candidate_dir = Path(candidate_dir)
    target_dir = Path(target_dir) if target_dir is not None else Path(ARTIFACTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Keep versioned model files for traceability, then switch the latest
    # model pointer and metadata. metrics.json is promoted last so readers
    # never see new metrics paired with an old model.
    for model_file in sorted(candidate_dir.glob("model_*.joblib")):
        if model_file.name == "model_latest.joblib":
            continue
        _atomic_copy(model_file, target_dir / model_file.name)

    for name in PRODUCTION_ARTIFACT_FILES:
        source = candidate_dir / name
        if source.exists():
            _atomic_copy(source, target_dir / name)


def _train_and_write(data_path: Path, output_dir: Path) -> dict:
    ensure_directories()
    df = pd.read_csv(data_path)
    X, y = load_dataset(data_path)

    numerical_features = [
        col for col in X.columns if col not in CATEGORICAL_FEATURES
    ]

    pipeline = build_pipeline(numerical_features)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    Path(MLRUNS_DIR).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(Path(MLRUNS_DIR).resolve().as_uri())
    mlflow.set_experiment("churn_baseline")

    with mlflow.start_run():
        pipeline.fit(X_train, y_train)

        y_pred_proba = pipeline.predict_proba(X_val)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_val, y_pred_proba))
        acc = float(accuracy_score(y_val, y_pred))

        mlflow.log_metric("roc_auc", roc_auc)
        mlflow.log_metric("accuracy", acc)

        version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model_path = output_dir / f"model_{version}.joblib"
        joblib.dump(pipeline, model_path)

        latest_path = output_dir / "model_latest.joblib"
        joblib.dump(pipeline, latest_path)

        mlflow.log_param("model_version", version)
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("solver", "lbfgs")
        mlflow.log_param("max_iter", 1000)
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("dataset", Path(data_path).name)

        metrics = {
            "roc_auc": roc_auc,
            "accuracy": acc,
        }
        _atomic_write_json(output_dir / "metrics.json", metrics)

        schema = {
            "categorical_features": CATEGORICAL_FEATURES,
            "numerical_features": numerical_features,
            "all_features": list(X.columns),
            "target": TARGET_COL,
        }
        _atomic_write_json(output_dir / "train_schema.json", schema)

        baseline_stats = {
            "numerical": {
                col: {
                    "mean": float(X_train[col].mean()),
                    "std": float(X_train[col].std()),
                }
                for col in numerical_features
            }
        }
        _atomic_write_json(output_dir / "baseline_stats.json", baseline_stats)

        print("Training completed")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Accuracy: {acc:.4f}")

        return {
            "roc_auc": roc_auc,
            "accuracy": acc,
        }


def main(
    data_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    promote: bool = True,
):
    """Train a model.

    When ``output_dir`` is provided, all artifacts are written only to that
    directory (used for isolated candidate training). Otherwise training runs
    in a staging directory and is atomically promoted to ``ARTIFACTS_DIR``.
    """
    resolved_data_path = Path(data_path) if data_path is not None else Path(DATA_PATH)

    if output_dir is not None:
        return _train_and_write(resolved_data_path, Path(output_dir))

    ensure_directories()
    artifacts_dir = Path(ARTIFACTS_DIR)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=".staging-", dir=artifacts_dir)
    )
    try:
        metrics = _train_and_write(resolved_data_path, staging_dir)
        if promote:
            promote_artifacts(staging_dir, artifacts_dir)
        return metrics
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the churn prediction model.")
    parser.add_argument(
        "--data-path",
        default=None,
        help="Path to a labeled CSV file (defaults to data/raw/churn-bigml-80.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Write candidate artifacts to this directory without promoting them.",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Train into a staging directory without updating production artifacts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_path=args.data_path,
        output_dir=args.output_dir,
        promote=not args.no_promote,
    )
