# Iris Model Serving: Reproducible MLOps Demo

[![CI](https://github.com/ervishal/my-first-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/ervishal/my-first-mlops/actions/workflows/ci.yml)

A compact end-to-end MLOps example: train a scikit-learn classifier, persist its model and evaluation metric, load it in a Flask prediction API, and package the service with Docker.

## What this demonstrates

- Deterministic train/test split for the Iris classification example
- Model artifact and held-out test accuracy written to `artifacts/`
- Command-line inference and HTTP inference
- GitHub Actions training and API regression tests on Python 3.11 and 3.12, with generated artifacts uploaded per run
- Docker packaging for the Flask service

## Run locally

Use Python 3.11 or 3.12. The Docker image uses Python 3.12.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python train.py
```

Training writes `artifacts/model.pkl` and `artifacts/metrics.json`. The metric is accuracy on the held-out test split; it is a demonstration result, not a production benchmark.

Run a prediction:

```bash
python run_model.py --input "[5.1, 3.5, 1.4, 0.2]"
```

Start the API:

```bash
python app.py
```

The service listens on port 5001. Check health and send a prediction:

```bash
curl http://127.0.0.1:5001/health
curl -X POST http://127.0.0.1:5001/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[5.1,3.5,1.4,0.2]}'
```

The prediction response contains the predicted Iris class as an integer (0, 1, or 2). The health endpoint confirms that the process is responding; it does not check model quality.

The `features` array must contain four finite numbers (sepal length, sepal width, petal length, petal width, in centimeters). Invalid JSON or features return a JSON error with HTTP 400. A non-JSON content type returns HTTP 415.

Run the API regression tests after training:

```bash
python -m unittest -v
```

## Run with Docker

```bash
docker build -t first-mlops .
docker run --rm -p 5001:5001 first-mlops
```

Then call the same health and prediction endpoints above.

## Repository map

| Path | Purpose |
| --- | --- |
| `train.py` | Train the classifier and write model plus metric |
| `run_model.py` | Load the saved model and predict from JSON features |
| `app.py` | Flask health and prediction endpoints |
| `Dockerfile` | Package and run the API on port 5001 |
| `test_app.py` | Check health, prediction, and invalid request handling |
| `.github/workflows/ci.yml` | Train and test on the configured Python versions, then upload artifacts |

## Scope

This is a learning and portfolio demo using scikit-learn's built-in Iris dataset. It illustrates a small reproducible workflow; it does not include a model registry, external data store, authentication, drift monitoring, or production deployment.
