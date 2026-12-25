# Labeled feedback data

Drift-triggered retraining reads newly collected, labeled customer data from
`data/feedback/labeled.csv` (or the path in `RETRAIN_DATA_PATH`). The original
baseline dataset in `data/raw/` is not used as a fallback for retraining.

The CSV must contain the same feature columns as the training schema plus the
`Churn` target column with binary labels (`0`/`1`, `true`/`false`, or
`yes`/`no`).

You can create this file in either of two ways:

1. Send labeled observations to the API:

   ```bash
   curl -X POST http://127.0.0.1:8000/feedback \
     -H "Content-Type: application/json" \
     -d '{"features": {...}, "churn": 1}'
   ```

2. Place an existing labeled CSV at `data/feedback/labeled.csv`.

Retraining is skipped when the feedback file is missing or cannot be trained
on; the current production model remains unchanged.
