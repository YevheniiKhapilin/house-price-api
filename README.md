# California Housing Price API

Python service that estimates the median home value of a California census block group. It trains and compares regression pipelines, serves the selected model through FastAPI, and records successful predictions in SQLite after sending the response.

## Quick start

```bash
docker compose run --build --rm trainer
docker compose up -d --wait api

curl -fsS http://localhost:8000/health
curl -fsS -H 'Content-Type: application/json' \
  --data @examples/prediction.json http://localhost:8000/predict
curl -fsS 'http://localhost:8000/stats?limit=5'
```

Open [Swagger UI](http://localhost:8000/docs) for the eight inputs and their validation ranges. The trainer needs network access the first time it fetches the dataset. The model and SQLite database persist in Docker volumes. `docker compose down` stops the API and keeps both volumes.

## Data and evaluation

The [California Housing dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) contains 20,640 block groups from the 1990 census. The target is expressed in $100,000 units. The API converts predictions to US dollars. The records represent neighborhoods and historical values.

An 80/20 split with seed 42 sets aside 4,128 rows for the final evaluation. On the training split, five-fold cross-validation compares linear regression with gradient boosting. Both use a scikit-learn pipeline with a fold-local `StandardScaler`. Out-of-fold RMSE selects the model. The selected model and linear baseline are evaluated on the held-out rows. MAE and RMSE are in US dollars. R² is unitless.

| Model | CV RMSE | Holdout MAE | Holdout RMSE | Holdout R² |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | $71,915.43 | $53,221.17 | $74,427.68 | 0.57727 |
| Gradient boosting | $51,685.13 | $35,744.37 | $52,436.26 | 0.79018 |

The training split had no missing feature values. Median income had the strongest Pearson correlation with the target (0.69). Average occupancy had a median of 2.82 and a maximum of 1,243.33. Average rooms had a median of 5.24 and a maximum of 141.91.

The trainer writes `models/metrics.json` with the full scores, model version, and training profile. The random split measures performance on similar census records. Spatial generalization and present-day valuations need separate evaluation.

## API

| Method | Path | Result |
| --- | --- | --- |
| GET | `/health` | Readiness status and loaded model version |
| POST | `/predict` | Estimated price in USD and model version |
| GET | `/stats?limit=10` | Logged count, average price, and newest prediction records |

```mermaid
flowchart LR
    Data["Census dataset"] --> Trainer["Training job"] --> Artifact["Versioned joblib artifact"]
    Artifact --> API["FastAPI inference"]
    API --> Client["Prediction response"]
    API --> Task["Background write"] --> DB["SQLite"]
    DB --> Stats["GET /stats"]
```

The API loads the model once at startup and runs inference in a thread pool. The background task records the inputs, output, UTC timestamp, model version, and inference latency through aiosqlite. A prediction can take a moment to appear in stats. An interrupted worker can lose pending writes. Request and error events are written as JSON to the console.

`MODEL_PATH`, `DB_PATH`, and `LOG_LEVEL` configure the API. Start the API with a trusted joblib artifact produced by the trainer. The Compose service listens on localhost.

## Run locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m ml.train
uvicorn app.main:app --no-access-log
```

For offline training, pass `--csv /path/to/data.csv` with the eight scikit-learn feature names and a `MedHouseVal` column in the original target units. Restart the API after retraining to load the new version.

```bash
ruff check .
black --check .
python -m pytest -q
```

Tests use synthetic data for the training smoke test and a temporary SQLite database for API and concurrent-write checks. CI also starts the Compose stack and exercises all three endpoints.
