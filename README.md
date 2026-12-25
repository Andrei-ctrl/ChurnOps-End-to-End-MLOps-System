# ChurnOps — End-to-End MLOps System

A production-oriented MLOps prototype for telecom customer churn prediction, connecting reproducible model training, REST inference, experiment tracking, operational monitoring, data drift detection and drift-triggered retraining.

## Architecture

The following UML sequence diagram describes the implemented lifecycle. Monitoring is invoked separately; the API does not schedule it.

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
    participant Drift as Evidently monitor
    participant Guard as Retraining guard
    Operator->>Train: Run initial training
    Train->>Data: Load labeled data
    Train->>Train: Preprocess, fit, evaluate
    Train->>MLflow: Log parameters and metrics
    Train->>Store: Save model, schema and metrics
    Operator->>API: Start service
    API->>Store: Load model and schema
    Client->>API: POST /predict
    API->>API: Validate features and predict
    API->>Logs: Record features and prediction
    API-->>Client: Churn probability and class
    Operator->>Drift: Run drift check
    Drift->>Logs: Extract inference features
    Drift->>Data: Load reference features
    Drift->>Drift: Generate HTML and JSON reports
    alt Drifted feature share >= 30% and cooldown permits
        Drift->>Guard: Launch retraining subprocess
        Guard->>Store: Read previous ROC-AUC
        Guard->>Train: Train candidate on labeled CSV
        Train->>Store: Overwrite latest artifacts
        Train-->>Guard: Return candidate metrics
        Guard->>Guard: Compare ROC-AUC with tolerance
        Note over Guard,Store: Rejection currently does not roll back artifacts
        Guard-->>Drift: Return
        Drift->>Store: Update retraining timestamp
    else No trigger
        Drift-->>Operator: No retraining
    end
    Note over API,Store: Restart API to load updated model
```

## Features

- **Training:** stratified 80/20 validation split of `churn-bigml-80.csv`, numerical standardization, categorical one-hot encoding and logistic regression in a single scikit-learn pipeline.
- **Evaluation:** ROC-AUC and accuracy, with local MLflow experiment tracking and versioned Joblib artifacts.
- **Serving:** FastAPI prediction endpoint with required-feature checks, churn probability and binary classification at a 0.5 threshold.
- **Observability:** structured Loguru prediction logs and Prometheus request-count and latency metrics.
- **Drift detection:** Evidently compares logged inference features with the original labeled CSV (excluding the target), producing HTML and JSON reports.
- **Retraining:** a subprocess is triggered when at least 30% of features drift and the cooldown permits it; a ROC-AUC comparison allows a tolerance of 0.01.
- **Testing and packaging:** pytest unit tests, Dockerfiles and an API Compose configuration.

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

After collecting representative prediction traffic, run:

```bash
python -m src.monitoring.drift_check
python -m mlflow ui --backend-store-uri ./mlruns
python -m pytest
```

Drift reports are written to `reports/drift/`. MLflow UI is available at its default local port 5000.

## Repository structure

| Path | Responsibility |
| --- | --- |
| [src/training/train.py](src/training/train.py) | Preprocessing, training, evaluation and artifact persistence |
| [src/training/retrain_with_guard.py](src/training/retrain_with_guard.py) | ROC-AUC comparison and retraining entry point |
| [src/service/app.py](src/service/app.py) | REST inference, logging and metrics |
| [src/monitoring/drift_check.py](src/monitoring/drift_check.py) | Log parsing, drift reports, trigger and cooldown |
| [data/raw/](data/raw/) | Telecom churn CSV datasets |
| [tests/unit/](tests/unit/) | Unit tests for drift, cooldown, log parsing and guard |
| [workflows/ci.yml](workflows/ci.yml) | CI workflow definition |
| [docker-compose.yml](docker-compose.yml) | API container configuration |

## Docker

After local training has generated model artifacts and the logs directory, the API can be built with:

```bash
docker compose up --build
```

The Compose file currently runs only the API on port 8000. A separate training Dockerfile is provided; its build expects local artifacts and an MLflow directory. The monitoring process and shared persistent volumes are not configured in Compose.

## Current limitations and next steps

This repository demonstrates the MLOps lifecycle rather than a fully autonomous production deployment.

- **Safe model promotion:** training writes the latest model and metrics before the guard evaluates them. Candidate artifacts should be isolated and promoted atomically only after acceptance.
- **Fresh labeled data:** retraining currently reuses the original CSV and fixed validation split; inference logs contain features, not observed churn labels. A labeled feedback pipeline is needed for genuine adaptation.
- **Scheduling and cooldown:** monitoring is manually invoked; the cooldown is currently set to zero hours for debugging.
- **Deployment:** the API loads the model at startup, so updated artifacts require a service restart or a future reload mechanism.
- **CI:** move the workflow definition into `.github/workflows/` to enable GitHub Actions discovery.
- **Operational hardening:** add integration tests, persistent volumes, input-data privacy controls, and proper Prometheus response formatting.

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
