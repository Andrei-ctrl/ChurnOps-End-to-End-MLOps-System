import json

from src.training import retrain_with_guard as guard_module
from src.training.retrain_with_guard import is_model_better, retrain_with_guard


def test_accept_when_no_previous_model():
    assert is_model_better(0.7, None) is True


def test_accept_when_better():
    assert is_model_better(0.75, 0.73) is True


def test_reject_when_worse():
    assert is_model_better(0.72, 0.73) is False


def test_accept_with_tolerance():
    assert is_model_better(0.729, 0.73, tolerance=0.01) is True


def _write_artifact_set(root, model_bytes, roc_auc):
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_latest.joblib").write_bytes(model_bytes)
    (root / "metrics.json").write_text(json.dumps({"roc_auc": roc_auc}))
    (root / "train_schema.json").write_text(json.dumps({"all_features": []}))
    (root / "baseline_stats.json").write_text(json.dumps({}))


def test_rejected_candidate_does_not_overwrite_production(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    _write_artifact_set(artifacts, b"old-model", 0.9)
    feedback = tmp_path / "labeled.csv"
    feedback.write_text("Churn\n0\n1\n")

    def fake_train(data_path=None, output_dir=None):
        _write_artifact_set(output_dir, b"new-model", 0.5)
        return {"roc_auc": 0.5, "accuracy": 0.5}

    monkeypatch.setattr(guard_module, "train_model", fake_train)

    assert retrain_with_guard(data_path=feedback, artifacts_dir=artifacts) is False
    assert (artifacts / "model_latest.joblib").read_bytes() == b"old-model"
    assert json.loads((artifacts / "metrics.json").read_text())["roc_auc"] == 0.9


def test_accepted_candidate_is_promoted(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    _write_artifact_set(artifacts, b"old-model", 0.7)
    feedback = tmp_path / "labeled.csv"
    feedback.write_text("Churn\n0\n1\n")

    def fake_train(data_path=None, output_dir=None):
        _write_artifact_set(output_dir, b"new-model", 0.85)
        (output_dir / "model_20260101_000000.joblib").write_bytes(b"new-model")
        return {"roc_auc": 0.85, "accuracy": 0.8}

    monkeypatch.setattr(guard_module, "train_model", fake_train)

    assert retrain_with_guard(data_path=feedback, artifacts_dir=artifacts) is True
    assert (artifacts / "model_latest.joblib").read_bytes() == b"new-model"
    assert json.loads((artifacts / "metrics.json").read_text())["roc_auc"] == 0.85
    assert (artifacts / "model_20260101_000000.joblib").exists()


def test_rejected_legacy_trainer_is_rolled_back(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    _write_artifact_set(artifacts, b"old-model", 0.9)
    feedback = tmp_path / "labeled.csv"
    feedback.write_text("Churn\n0\n1\n")

    def fake_train():
        # Simulates an older trainer that writes straight into production.
        _write_artifact_set(artifacts, b"new-model", 0.1)
        (artifacts / "model_20260101_000000.joblib").write_bytes(b"new-model")
        return {"roc_auc": 0.1, "accuracy": 0.1}

    monkeypatch.setattr(guard_module, "train_model", fake_train)

    assert retrain_with_guard(data_path=feedback, artifacts_dir=artifacts) is False
    assert (artifacts / "model_latest.joblib").read_bytes() == b"old-model"
    assert json.loads((artifacts / "metrics.json").read_text())["roc_auc"] == 0.9
    assert not (artifacts / "model_20260101_000000.joblib").exists()


def test_missing_feedback_data_skips_retraining(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    _write_artifact_set(artifacts, b"old-model", 0.9)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("trainer should not be called without feedback data")

    monkeypatch.setattr(guard_module, "train_model", fail_if_called)

    assert (
        retrain_with_guard(
            data_path=tmp_path / "missing.csv", artifacts_dir=artifacts
        )
        is False
    )
    assert (artifacts / "model_latest.joblib").read_bytes() == b"old-model"
