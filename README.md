# ChurnOps — End-to-End MLOps System

A production-oriented MLOps prototype for telecom customer churn prediction, connecting reproducible model training, REST inference, experiment tracking, operational monitoring, data drift detection and drift-triggered retraining with safe model promotion.

## Architecture

The following UML sequence diagram describes the implemented lifecycle. Monitoring runs as a separate process or Compose service; the API does not schedule it.

```mermaid
sequenceDiagram
    actor Operator
    actor Client
    participant Train as Training pipeline
    participant Data as Labeled CSV
    participant MLflow
    participant Store as Model artifacts
    participant API as FastAPI
    participant Logs as Inference logs
    participant Feedback as Labeled feedback
    participant Drift as Evidently monitor
    participant Guard as Retraining guard
    Operator->>Train: Run initial training
    Train->>Data: Load baseline labeled data
    Train->>Train: Preprocess, fit, evaluate in staging
    Train->>MLflow: Log parameters and metrics
    Train->>Store: Atomically promote model, schema and metrics
    Operator->>API: Start service
    API->>Store: Load model and schema
    Client->>API: POST /predict
    API->>API: Validate features, predict, reload artifacts if changed
    API->>Logs: Record features and prediction
    API-->>Client: Churn probability and class
    Client->>API: POST /feedback with observed churn label
    API->>Feedback: Append labeled row
    Operator->>Drift: Run drift check
    Drift->>Logs: Extract inference features
    Drift->>Data: Load reference features
    Drift->>Drift: Generate HTML and JSON reports
    alt Drifted feature share >= 30% and cooldown permits
        Drift->>Guard: Launch retraining subprocess
        Guard->>Feedback: Load newly collected labeled data
        Guard->>Store: Read previous ROC-AUC
        Guard->>Train: Train isolated candidate
        Train-->>Guard: Return candidate metrics and staged artifacts
        alt Candidate ROC-AUC >= previous ROC-AUC - tolerance
            Guard->>Store: Atomically promote candidate artifacts
        else Candidate rejected
            Guard->>Guard: Discard staging directory, previous model untouched
        end
        Drift->>Store: Update retraining timestamp
    else No trigger
        Drift-->>Operator: No retraining
    end
    Note over API,Store: API detects changed model artifact and reloads without restart
```

## Features

- **Training:** stratified 80/20 validation split of `churn-bigml-80.csv`, numerical standardization, categorical one-hot encoding and logistic regression in a single scikit-learn pipeline.
- **Evaluation:** ROC-AUC and accuracy, with local MLflow experiment tracking and versioned Joblib artifacts.
- **Safe model promotion:** training writes candidate artifacts to a staging directory; the guard promotes them atomically only after accepting the candidate. Rejected candidates are discarded and the previous production model remains intact.
- **Serving:** FastAPI prediction endpoint with required-feature checks, churn probability and binary classification at a 0.5 threshold.
- **Hot model reload:** the API checks model and schema metadata on requests and reloads promoted artifacts automatically without a restart.
- **Observability:** structured Loguru prediction logs, Prometheus request-count and latency metrics, and a proper Prometheus content type on `/metrics`.
- **Drift detection:** Evidently compares logged inference features with the original labeled CSV (excluding the target), producing HTML and JSON reports.
- **Labeled feedback collection:** `POST /feedback` records later-observed churn labels in `data/feedback/labeled.csv` for retraining.
- **Retraining:** a subprocess is triggered when at least 30% of features drift and the 24-hour cooldown (configurable with `RETRAIN_COOLDOWN_HOURS`) permits it. Retraining uses only newly collected labeled feedback data, compares candidate ROC-AUC with the current production model using a tolerance of 0.01, and promotes only accepted candidates.
- **Testing and packaging:** pytest unit tests, GitHub Actions CI under `.github/workflows/ci.yml`, Dockerfiles and a full Docker Compose stack.

## Quick start

Use Python 3.11 from the repository root.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.training.train
python -m uvicorn src.service.app:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to explore the API.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /health | Service and model-loaded status |
| POST | /predict | Customer churn probability and binary prediction |
| POST | /feedback | Record an observed churn label for retraining |
| GET | /metrics | Prometheus metric payload |

To generate a valid prediction from an existing sample, run this in another terminal:

```python
import json
import pandas as pd
from urllib.request import Request, urlopen

features = pd.read_csv("data/raw/churn-bigml-20.csv").drop(columns=["Churn"]).iloc[0].to_dict()
request = Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps({"features": features}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urlopen(request).read().decode())
```

After collecting representative prediction traffic and labeled feedback, run:

```bash
python -m src.monitoring.drift_check
python -m mlflow ui --backend-store-uri ./mlruns
python -m pytest
```

Drift reports are written to `reports/drift/`. MLflow UI is available at its default local port 5000.

### Labeled feedback data

Retraining does not reuse the original baseline dataset. It reads newly collected labeled data from `data/feedback/labeled.csv` (override with `RETRAIN_DATA_PATH`). Record labels through the API:

```bash
curl -X POST http://127.0.0.1:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"features": {...}, "churn": 1}'
```

Or place a labeled CSV at that path. The file must contain the training feature columns plus the `Churn` target with binary labels. See [data/feedback/README.md](data/feedback/README.md). If no usable feedback data exists, retraining is skipped and the production model and cooldown state remain unchanged.

## Repository structure

| Path | Responsibility |
| --- | --- |
| [src/training/train.py](src/training/train.py) | Preprocessing, training, evaluation, staging and atomic artifact promotion |
| [src/training/retrain_with_guard.py](src/training/retrain_with_guard.py) | Feedback-data loading, isolated candidate training, ROC-AUC guard and promotion/rollback |
| [src/service/app.py](src/service/app.py) | REST inference, feedback collection, loguru logs, metrics and hot model reload |
| [src/monitoring/drift_check.py](src/monitoring/drift_check.py) | Log parsing, drift reports, trigger and cooldown |
| [data/raw/](data/raw/) | Telecom churn CSV baseline datasets |
| [data/feedback/](data/feedback/) | Labeled feedback data location and format notes |
| [tests/unit/](tests/unit/) | Unit tests for drift, cooldown, log parsing, guard and hot reload |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | GitHub Actions CI workflow |
| [docker-compose.yml](docker-compose.yml) | Full local MLOps stack (training, API, MLflow, monitoring) |

## Docker

The Compose stack runs the complete local lifecycle:

```bash
docker compose up --build
```

- `train` performs initial training and writes model artifacts to a shared volume; the API waits for it to complete successfully.
- `api` serves predictions on [http://localhost:8000](http://localhost:8000) and shares artifacts, logs and feedback data with the other services.
- `mlflow` serves the local experiment tracking UI on [http://localhost:5000](http://localhost:5000).
- `monitor` runs `src.monitoring.drift_check` periodically (default every 300 seconds, configurable with `DRIFT_CHECK_INTERVAL_SECONDS`) using the shared artifacts, inference logs, reports and feedback data.

Named volumes persist artifacts, inference logs, drift reports and MLflow runs. Baseline data and collected feedback are bind-mounted from `./data`.

## Current limitations and next steps

This repository demonstrates the MLOps lifecycle rather than a fully autonomous production deployment. Remaining hardening work:

- **Feedback quality and privacy:** `/feedback` is unauthenticated and stores raw feature payloads; production use needs authentication, validation, privacy controls and label-delay handling.
- **Monitoring cadence:** drift checks run on a configurable interval rather than an event-driven production scheduler; the cooldown defaults to 24 hours via `RETRAIN_COOLDOWN_HOURS`.
- **Operational hardening:** add integration tests, authentication, persistent external artifact storage and alerting; monitor the MLflow server for production use.
- **Model scope:** retraining currently evaluates a fixed logistic regression pipeline on labeled feedback data; additional model families and automated hyperparameter selection are future work.

## Technology stack

Python 3.11 · pandas · NumPy · scikit-learn · FastAPI · Pydantic · Uvicorn · MLflow · Evidently · Prometheus client · Loguru · pytest · Docker

## Example outputs

The following screenshots illustrate the original project demonstration.

### System overview

<img width="1511" height="749" alt="image" src="https://github.com/user-attachments/assets/0b712371-0b31-4d65-861b-9fc016bd4660" />

### Low churn probability

<img width="1417" height="796" alt="image" src="https://github.com/user-attachments/assets/bab0943e-624a-4b0c-98fd-c8d370a9f160" />

### High churn probability

<img width="1415" height="819" alt="image" src="https://github.com/user-attachments/assets/6fc29549-a5fc-47ce-b133-7ed5806d0d21" />

### Drift detection

<img width="1236" height="254" alt="image" src="https://github.com/user-attachments/assets/2f857494-c0ba-4f8c-bfa2-bd5a50954ac2" />
