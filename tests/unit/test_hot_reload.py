import json
from pathlib import Path

import joblib
import numpy as np

from src.service import app as app_module


class DummyModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, df):
        p = self.probability
        rows = []
        for _ in range(len(df)):
            rows.append([1.0 - p, p])
        return np.array(rows)


def _write_model_and_schema(model_path: Path, schema_path: Path, probability: float):
    joblib.dump(DummyModel(probability), model_path)
    schema_path.write_text(
        json.dumps(
            {
                "all_features": ["Account length"],
                "numerical_features": ["Account length"],
                "categorical_features": [],
                "target": "Churn",
            }
        )
    )


def test_model_reloads_without_restart(tmp_path, monkeypatch):
    model_path = tmp_path / "model_latest.joblib"
    schema_path = tmp_path / "train_schema.json"
    _write_model_and_schema(model_path, schema_path, 0.2)

    monkeypatch.setattr(app_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(app_module, "SCHEMA_PATH", schema_path)
    monkeypatch.setattr(app_module, "model", None)
    monkeypatch.setattr(app_module, "_loaded_signature", None)

    request = app_module.PredictionRequest(features={"Account length": 10})
    first = app_module.predict(request)
    assert first.churn_prediction == 0
    assert abs(first.churn_probability - 0.2) < 1e-9

    # Promote a new artifact set while the service is "running".
    new_model_path = tmp_path / "model_new.joblib"
    _write_model_and_schema(new_model_path, schema_path, 0.9)
    new_model_path.replace(model_path)

    second = app_module.predict(request)
    assert second.churn_prediction == 1
    assert abs(second.churn_probability - 0.9) < 1e-9


def test_feedback_appends_labeled_row(tmp_path, monkeypatch):
    model_path = tmp_path / "model_latest.joblib"
    schema_path = tmp_path / "train_schema.json"
    feedback_path = tmp_path / "feedback" / "labeled.csv"
    _write_model_and_schema(model_path, schema_path, 0.5)

    monkeypatch.setattr(app_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(app_module, "SCHEMA_PATH", schema_path)
    monkeypatch.setattr(app_module, "FEEDBACK_DATA_PATH", feedback_path)
    monkeypatch.setattr(app_module, "model", None)
    monkeypatch.setattr(app_module, "_loaded_signature", None)

    request = app_module.FeedbackRequest(
        features={"Account length": 10},
        churn="yes",
    )
    result = app_module.feedback(request)
    assert result["label"] == 1
    assert feedback_path.exists()
    assert feedback_path.read_text().splitlines() == [
        "Account length,Churn",
        "10,1",
    ]
