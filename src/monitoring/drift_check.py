import ast
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "churn-bigml-80.csv"
LOG_PATH = PROJECT_ROOT / "logs" / "api.log"
REPORTS_DIR = PROJECT_ROOT / "reports" / "drift"
STATE_PATH = PROJECT_ROOT / "artifacts" / "retrain_state.json"
COOLDOWN_HOURS = float(os.getenv("RETRAIN_COOLDOWN_HOURS", "24"))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_inference_data():
    records = []

    if not Path(LOG_PATH).exists():
        return pd.DataFrame(records)

    with open(LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Loguru stores the message as a string
            msg = obj.get("record", {}).get("message")
            if not msg:
                continue

            # message is a string representation of a dict
            try:
                payload = ast.literal_eval(msg)
            except (ValueError, SyntaxError):
                try:
                    payload = json.loads(msg)
                except (TypeError, json.JSONDecodeError):
                    continue

            if isinstance(payload, dict) and payload.get("event") == "prediction":
                features = payload.get("features")
                if isinstance(features, dict):
                    records.append(features)

    return pd.DataFrame(records)


def should_retrain(drift_report: dict, threshold: float = 0.3) -> bool:
    metrics = drift_report.get("metrics", [])

    drift_metric = next(
        (
            m["result"]
            for m in metrics
            if m.get("metric") == "DatasetDriftMetric"
        ),
        None,
    )

    if drift_metric is None:
        print("No DatasetDriftMetric found — cannot decide retraining.")
        return False

    drifted = drift_metric["number_of_drifted_columns"]
    total = drift_metric["number_of_columns"]
    share = drift_metric["share_of_drifted_columns"]

    print(f"Drifted features: {drifted}/{total} ({share:.2%})")

    return share >= threshold


def can_retrain() -> bool:
    now = datetime.now(timezone.utc)

    # No state file → allow retraining
    if not STATE_PATH.exists():
        return True

    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return True  # empty file → allow retraining
            state = json.loads(content)
        last_retrain = datetime.fromisoformat(state["last_retrain"])
    except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError):
        return True  # corrupted file → allow retraining

    if last_retrain.tzinfo is None:
        last_retrain = last_retrain.replace(tzinfo=timezone.utc)

    elapsed = (now - last_retrain).total_seconds() / 3600
    if elapsed < COOLDOWN_HOURS:
        print(f"Cooldown active ({elapsed:.2f}h elapsed)")
        return False

    return True


def update_retrain_state():
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"last_retrain": datetime.now(timezone.utc).isoformat()},
            f,
            indent=2,
        )


def trigger_retraining() -> int:
    """Run the guarded retraining subprocess and return its exit code.

    Exit codes from the guard: 0 = candidate promoted, 1 = candidate rejected,
    2 = retraining could not run (for example no labeled feedback data).
    """
    print("Triggering automatic retraining...")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.training.retrain_with_guard",
        ],
        cwd=PROJECT_ROOT,
        check=False,
    )
    return result.returncode


def main():
    if not LOG_PATH.exists():
        print("No inference logs found. Run predictions first.")
        return

    current_data = load_inference_data()
    if current_data.empty:
        print("No prediction records found.")
        return

    reference_data = pd.read_csv(DATA_PATH)
    reference_data = reference_data.drop(columns=["Churn"])

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    drift_json = report.as_dict()

    with open(REPORTS_DIR / "drift_summary.json", "w", encoding="utf-8") as f:
        json.dump(drift_json, f, indent=2)

    output_path = REPORTS_DIR / "drift_report.html"
    report.save_html(str(output_path))

    print(f"Drift report saved to: {output_path}")

    if should_retrain(drift_json):
        if can_retrain():
            print("Drift threshold exceeded — retraining triggered.")
            return_code = trigger_retraining()
            if return_code == 0:
                print("Retraining accepted and production model updated.")
                update_retrain_state()
            elif return_code == 1:
                print(
                    "Retraining candidate rejected; production model was not changed."
                )
                update_retrain_state()
            elif return_code == 2:
                print(
                    "Retraining skipped: no usable labeled feedback data. "
                    "Production model and cooldown state were not changed."
                )
            else:
                print(
                    f"Retraining failed with exit code {return_code}; "
                    "production model was not changed."
                )
        else:
            print("Drift detected but cooldown prevents retraining.")
    else:
        print("Drift within acceptable range — no retraining needed.")


if __name__ == "__main__":
    main()
