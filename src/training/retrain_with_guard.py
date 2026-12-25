import argparse
import inspect
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from src.training.train import main as train_model
from src.training.train import promote_artifacts

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
FEEDBACK_DATA_PATH = PROJECT_ROOT / "data" / "feedback" / "labeled.csv"

TRACKED_ARTIFACTS = (
    "model_latest.joblib",
    "metrics.json",
    "train_schema.json",
    "baseline_stats.json",
)


def is_model_better(
    new_auc: float,
    old_auc: float | None,
    tolerance: float = 0.0,
) -> bool:
    if old_auc is None:
        return True
    return new_auc >= old_auc - tolerance


def resolve_retrain_data_path(data_path: Path | str | None = None) -> Path:
    """Return the labeled feedback dataset used for retraining.

    Retraining deliberately does not fall back to the original baseline CSV:
    it must use newly collected, labeled feedback data.
    """
    if data_path is not None:
        return Path(data_path)

    env_path = os.getenv("RETRAIN_DATA_PATH") or os.getenv("FEEDBACK_DATA_PATH")
    if env_path:
        path = Path(env_path)
        return path if path.is_absolute() else PROJECT_ROOT / path

    return Path(FEEDBACK_DATA_PATH)


def _read_current_auc(metrics_path: Path) -> float | None:
    if not metrics_path.exists():
        return None
    try:
        with open(metrics_path, encoding="utf-8") as f:
            current_metrics = json.load(f)
        return float(current_metrics["roc_auc"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _snapshot_artifacts(artifacts_dir: Path):
    backup_dir = Path(tempfile.mkdtemp(prefix="churnops-backup-"))
    existing = set()
    for name in TRACKED_ARTIFACTS:
        source = artifacts_dir / name
        if source.exists():
            shutil.copy2(source, backup_dir / name)
            existing.add(name)

    versioned_models = {
        path.name for path in artifacts_dir.glob("model_*.joblib")
    }
    return backup_dir, existing, versioned_models


def _restore_artifacts(
    artifacts_dir: Path,
    backup_dir: Path,
    existing: set[str],
    versioned_models: set[str],
):
    """Restore production artifacts after a rejected or failed candidate."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    for model_file in artifacts_dir.glob("model_*.joblib"):
        if model_file.name not in versioned_models:
            model_file.unlink(missing_ok=True)

    from src.training.train import _atomic_copy

    for name in TRACKED_ARTIFACTS:
        destination = artifacts_dir / name
        if name in existing:
            _atomic_copy(backup_dir / name, destination)
        elif destination.exists():
            destination.unlink(missing_ok=True)


def _train_candidate(data_path: Path, candidate_dir: Path):
    """Call the configured trainer, passing only arguments it accepts.

    This keeps the guard compatible with simpler test doubles while the real
    trainer receives an isolated candidate directory.
    """
    try:
        signature = inspect.signature(train_model)
    except (TypeError, ValueError):
        # Some callables (for example certain mocks) expose no useful
        # signature; fall back to the original no-argument contract.
        return train_model()

    parameters = signature.parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    kwargs = {}
    if "data_path" in parameters or accepts_kwargs:
        kwargs["data_path"] = data_path
    if "output_dir" in parameters or accepts_kwargs:
        kwargs["output_dir"] = candidate_dir
    return train_model(**kwargs)


def retrain_with_guard(
    data_path: Path | str | None = None,
    artifacts_dir: Path | str | None = None,
    tolerance: float = 0.01,
) -> bool:
    """Train a candidate on fresh labeled data and promote it only if it passes."""
    print("Starting retraining with performance guard...")

    artifacts_dir = (
        Path(artifacts_dir) if artifacts_dir is not None else Path(ARTIFACTS_DIR)
    )
    metrics_path = artifacts_dir / "metrics.json"
    current_roc_auc = _read_current_auc(metrics_path)

    resolved_data_path = resolve_retrain_data_path(data_path)
    if not resolved_data_path.exists():
        print(
            "Retraining skipped: no newly collected labeled data found at "
            f"{resolved_data_path}."
        )
        return False

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    backup_dir, existing, versioned_models = _snapshot_artifacts(artifacts_dir)
    candidate_dir = Path(
        tempfile.mkdtemp(prefix=".candidate-", dir=artifacts_dir)
    )

    try:
        try:
            new_metrics = _train_candidate(resolved_data_path, candidate_dir)
        except Exception as exc:
            _restore_artifacts(
                artifacts_dir, backup_dir, existing, versioned_models
            )
            print(f"Retraining failed: {exc}")
            return False

        try:
            new_roc_auc = float(new_metrics["roc_auc"])
        except (KeyError, TypeError, ValueError) as exc:
            _restore_artifacts(
                artifacts_dir, backup_dir, existing, versioned_models
            )
            print(f"Retraining failed: trainer returned invalid metrics ({exc}).")
            return False

        candidate_ready = (
            (candidate_dir / "model_latest.joblib").exists()
            and (candidate_dir / "metrics.json").exists()
        )

        if not is_model_better(new_roc_auc, current_roc_auc, tolerance=tolerance):
            if not candidate_ready:
                _restore_artifacts(
                    artifacts_dir, backup_dir, existing, versioned_models
                )
            previous = (
                f"{current_roc_auc:.4f}"
                if current_roc_auc is not None
                else "none"
            )
            print(
                f"New model rejected: ROC-AUC {new_roc_auc:.4f} "
                f"< current {previous} - tolerance {tolerance:.4f}"
            )
            return False

        if candidate_ready:
            promote_artifacts(candidate_dir, artifacts_dir)
        else:
            # The trainer wrote directly to production (legacy/test double).
            # Keep its output only because the guard accepted it.
            pass

        print(
            f"New model accepted: ROC-AUC {new_roc_auc:.4f} "
            f"(previous {current_roc_auc})"
        )
        return True
    finally:
        shutil.rmtree(candidate_dir, ignore_errors=True)
        shutil.rmtree(backup_dir, ignore_errors=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Retrain on labeled feedback data and promote only if ROC-AUC passes the guard."
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help=(
            "Labeled feedback CSV. Defaults to RETRAIN_DATA_PATH or "
            "data/feedback/labeled.csv."
        ),
    )
    return parser.parse_args()


def cli() -> int:
    args = parse_args()
    try:
        accepted = retrain_with_guard(data_path=args.data_path)
    except Exception as exc:
        print(f"Retraining failed: {exc}")
        return 2

    if accepted:
        return 0

    resolved = resolve_retrain_data_path(args.data_path)
    if not resolved.exists():
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(cli())
