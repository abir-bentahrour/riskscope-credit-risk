# RiskScope – Explainable AI for Credit Risk Assessment

[![CI](https://github.com/abir-bentahrour/riskscope-credit-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/abir-bentahrour/riskscope-credit-risk/actions/workflows/ci.yml)
<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Production-grade explainable ML component for credit default risk assessment using Bondora Public Loan Data (SE4AI 2026-2027).

## Dataset & Access

This project uses `LoanData.csv` from **Bondora Public Reports** (`409,951` European consumer loan records × `97` columns; `266,482` completed loans with `Status` ∈ `{Repaid, Late}`).

To obtain the dataset:
1. Download the public LoanData CSV from <https://www.bondora.com/en/public-reports> (or your local copy of `LoanData.csv`).
2. Place it at `data/raw/LoanData.csv` (excluded from Git via `.gitignore` and tracked via DVC in Milestone 2).

## Course Milestones (SEAES-CS2627)

### Milestone 1 — Inception
- **Project structure & dependency management:** Standardized via Cookiecutter Data Science and `uv` ([pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [riskscope/](riskscope/)).
- **Problem framing & ML Canvas:** Defined value proposition, evaluation metrics (ROC-AUC, PR-AUC, Brier Score), anti-leakage/fairness boundaries, and EU AI Act High-Risk context in [docs/ml_canvas.md](docs/ml_canvas.md) ([PDF version](docs/ml_canvas.pdf)).
- **Git workflow:** Feature/milestone branch workflow (`main` + `milestone-1` PRs).

### Milestone 2 — Reproducibility
- **Git / GitHub Flow:** Dedicated milestone and feature branches (`milestone-2`, `feature/dvc-integration`, `feature/mlflow-integration`).
- **Data & pipeline versioning (DVC):**
  - Raw dataset tracked via [data/raw/LoanData.csv.dvc](data/raw/LoanData.csv.dvc) (MD5 hash, ~229.7 MB excluded from Git) and pushed to a local DVC remote (`local_storage`).
  - Reproducible 4-stage pipeline defined in [dvc.yaml](dvc.yaml) and locked in [dvc.lock](dvc.lock): `prepare` ([dataset.py](riskscope/dataset.py)) → `features` ([features.py](riskscope/features.py)) → `train` ([train.py](riskscope/modeling/train.py)) → `evaluate` ([predict.py](riskscope/modeling/predict.py)).
  - Final test metrics tracked in Git via [reports/metrics.json](reports/metrics.json).
- **Experiment tracking (MLflow):**
  - Local SQLite tracking store (`sqlite:///mlflow.db`, ignored by Git), experiment `riskscope-credit-risk` in [riskscope/modeling/train.py](riskscope/modeling/train.py).
  - Model comparison on the stratified test set (53,297 completed loans):

| Model | ROC-AUC | PR-AUC | F1 | Recall | Precision | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | 0.7165 | 0.5937 | 0.5343 | 0.4794 | 0.6034 | 0.2090 |
| `random_forest` | 0.7533 | 0.6491 | 0.5930 | 0.5557 | 0.6356 | 0.1981 |
| **`hist_gradient_boosting` (best)** | **0.7670** | **0.6681** | **0.6259** | **0.6125** | **0.6399** | **0.1917** |

  - View the dashboard locally: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`
- **Note on DagsHub:** New account registrations were closed on `dagshub.com` (*"Registration is closed"*) at the time of development, so DVC remote storage (`local_storage`) and MLflow tracking (`sqlite:///mlflow.db`) are configured locally for full reproducibility.

### Milestone 3 — Quality Assurance (QA)
- **Linting & formatting (`Ruff`):** Verified cleanly with `ruff check .` (`All checks passed!`).
- **Automated unit & data tests (`Pytest`):**
  - [tests/test_data.py](tests/test_data.py): verifies no data-leakage or protected (`Gender`) columns enter model training, validates domain ratio engineering (`LoanToIncome`, `PaymentToIncome` including division-by-zero protection), and checks processed splits cleanliness.
  - [tests/test_model.py](tests/test_model.py): enforces minimum quality thresholds (`ROC-AUC >= 0.70`, `PR-AUC >= 0.55`, `Brier Score <= 0.25`) plus behavioral checks (determinism and directional sensitivity to interest rate).
  - Run locally: `python -m pytest -v` (`6 passed`).
- **Data validation (`Great Expectations`):**
  - [riskscope/validate_data.py](riskscope/validate_data.py): validates processed `train.csv` and `test.csv` against 9 schema, nullability, range, and category expectations.
  - Report saved to [reports/data_validation.json](reports/data_validation.json) (`9/9` passed on both splits).
- **Integrity, train/test drift & fairness audit (Deepchecks equivalent):**
  - [riskscope/audit_model.py](riskscope/audit_model.py): checks single-value columns, high missingness (>20%), train/test drift (KS statistic & PSI), and disaggregated fairness metrics across `Gender` and `Country` on `audit_test.csv` (report: [reports/data_and_fairness_audit.json](reports/data_and_fairness_audit.json)).
  - *Note:* `deepchecks==0.19.1` is incompatible with `scikit-learn==1.10.0` (removed `max_error` scorer) and `pkg_resources` removal; to preserve compatibility with the trained model and MLflow, these checks are implemented directly with `scipy`/`scikit-learn`.

### Milestone 4 — API, UI, MCP & Documentation
- **REST API (`FastAPI` + `Pydantic`):**
  - [riskscope/api.py](riskscope/api.py): `GET /health` and synchronous `POST /predict` (reusing shared `models/preprocessor.joblib` and `add_domain_ratios`, returning default probability, `Low`/`Medium`/`High` risk level, and human-in-the-loop recommendation).
  - Tested via `TestClient` in [tests/test_api.py](tests/test_api.py) (`4 passed`).
  - Run locally: `python -m uvicorn riskscope.api:app --reload` → Swagger UI at `/docs`.
- **Interactive Demo UI (`Gradio`):**
  - [riskscope/ui.py](riskscope/ui.py): clean form with readable labels, collapsible advanced options, Low/High-Risk presets, and color-coded risk card mounted at `/gradio`.
- **MCP Server (`mcp[cli]` v2 `MCPServer`):**
  - [riskscope/mcp_server.py](riskscope/mcp_server.py): exposes `assess_credit_risk` and `get_model_metrics` as MCP tools; tested in [tests/test_mcp.py](tests/test_mcp.py) (`3 passed`).
  - Run locally: `python -m riskscope.mcp_server`.
- **Model & Dataset Cards:**
  - [docs/model_card.md](docs/model_card.md) (9 sections following Mitchell et al., 2019, including disaggregated fairness audit by `Gender` and `Country`).
  - [docs/dataset_card.md](docs/dataset_card.md) (Bondora Public Loan Data provenance, filtering, anti-leakage exclusions, and known quality issues).

### Milestone 5 — Deployment & CI/CD
- **Containerization (`Docker`):**
  - [Dockerfile](Dockerfile): `python:3.12-slim` image with pinned `uv` (`0.13.15`), dependency layer caching, non-root `USER app`, JSON exec-form `CMD` for `SIGTERM`, and `/health` `HEALTHCHECK`.
  - [.dockerignore](.dockerignore): excludes local environments, raw data, caches, and tracking DBs.
- **Orchestration (`Docker Compose`):**
  - [compose.yaml](compose.yaml): runs `riskscope-api` (FastAPI + Gradio UI on port `8000`, read-only `models/` and `reports/` mounts) together with `mlflow` (`ghcr.io/mlflow/mlflow:v3.19.0`, port `5000`, persistent `mlflow_data` volume).
  - Run locally: `docker compose up --build`.
- **CI/CD (`GitHub Actions`):**
  - [.github/workflows/ci.yml](.github/workflows/ci.yml): runs on pushes and PRs to `main` and `milestone-*`; executes `uv sync --frozen`, `ruff check .`, `pytest -v`, and verifies the `Dockerfile` builds via `docker/build-push-action`.
  - Tests requiring DVC-tracked binaries (`models/model.joblib`, `models/preprocessor.joblib`) are automatically skipped in CI when absent, while all unit, schema, validation, health, and metrics checks run.
- **Cloud Deployment (`Render`):**
  - [render.yaml](render.yaml): Render Blueprint (Docker runtime, free tier, `healthCheckPath: /health`, auto-deploy from `main`).
  - `MODEL_BASE_URL` downloads `model.joblib` and `preprocessor.joblib` from the `v0.1.0` GitHub Release on startup when not mounted locally (keeping large/binary artifacts out of Git history).
  - **Live deployment:** `https://riskscope-api.onrender.com` ([`/health`](https://riskscope-api.onrender.com/health), [`/docs`](https://riskscope-api.onrender.com/docs), [`/gradio`](https://riskscope-api.onrender.com/gradio/)). *Note: Render's free tier spins down after inactivity (~50 s cold start).*

### Milestone 6 — Monitoring
- **Metrics & Alerting (`Prometheus`):**
  - [riskscope/api.py](riskscope/api.py) exposes `GET /metrics` with `prometheus-client`: Counters (`riskscope_http_requests_total`, `riskscope_predictions_total{risk_level}`), Histograms (`riskscope_prediction_latency_seconds`, `riskscope_default_probability`), and Gauge (`riskscope_in_flight_requests`). *Note:* Histograms are used rather than Summaries because they are aggregatable across instances and Python's `prometheus_client` does not expose Summary quantiles.
  - Scrape config ([monitoring/prometheus.yml](monitoring/prometheus.yml), `15s` interval) and 4 alert rules ([monitoring/alerts.yml](monitoring/alerts.yml): `RiskScopeApiDown`, `RiskScopeHighPredictionLatency` p95 > 500 ms, `RiskScopeHighErrorRate` 5xx > 5%, and `RiskScopeHighRiskPredictionSpike` > 60% `High` predictions as an early *prediction drift* signal).
- **Dashboarding (`Grafana`):**
  - Auto-provisioned 5-panel dashboard ([monitoring/grafana/dashboards/riskscope-overview.json](monitoring/grafana/dashboards/riskscope-overview.json)) following course best practices (≤ 5 graphs/console, units, Y-axis labels, legends, and descriptions; alerting handled in Prometheus, not on dashboards).
  - Full local stack orchestrated via [compose.yaml](compose.yaml): `riskscope-api` (`:8000`), `mlflow` (`:5000`), `prometheus` (`:9090`), and `grafana` (`:3000`). Run locally: `docker compose up --build`.
- **Load Testing (`Locust`):**
  - [monitoring/locustfile.py](monitoring/locustfile.py) simulates concurrent users sending `GET /health` and `POST /predict` requests (alternating Low- and High-risk profiles).
  - Local headless baseline (`10` users, spawn `2/s`, `15s`; [reports/locust_baseline_stats.csv](reports/locust_baseline_stats.csv)): `105` requests, `0%` errors, `8.40` req/s — `/health` p50 `7 ms` / p95 `34 ms`; `/predict` p50 `56 ms` / p95 `570 ms`.
  - Run interactively: `uv run locust -f monitoring/locustfile.py --host http://127.0.0.1:8000` (UI at `http://localhost:8089`).
- **Data Drift Monitoring (`Evidently`):**
  - [riskscope/monitor_drift.py](riskscope/monitor_drift.py) runs `DataDriftPreset` (`include_tests=True`) comparing `5,000` rows of `train.csv` (reference) against `test.csv` (baseline) and a simulated credit-stress batch (`> 1,000` rows → normed Wasserstein / Jensen-Shannon distances, threshold `>= 0.1`).
  - Summary tracked in [reports/evidently_drift_summary.json](reports/evidently_drift_summary.json):
    - Baseline (`train` vs `test`): **`24/24` tests passed** (`0/23` drifted columns, `0.0%`).
    - Simulated credit stress (`AppliedAmount`, `Interest`, `IncomeTotal`, `DebtToIncome`, `FreeCash`): **`19/24` tests passed** — detected **exactly all 5 drifted columns** (`5/23 = 21.74%`).
  - *Compatibility note:* `evidently==0.7.23` fails to import with `pandas>=3` (`infer_dtype_from_object` removed), so `pandas<3` (`2.3.3`) is pinned in [pyproject.toml](pyproject.toml) (verified cleanly with Ruff, Pytest `14 passed`, and Great Expectations).
  - Regenerate the interactive HTML report locally (`reports/evidently_drift_report.html`, git-ignored due to ~5 MB bundled Plotly assets): `python -m riskscope.monitor_drift`.
- **External Availability Monitoring (`Better Stack`):**
  - Active free-tier uptime monitor targeting `https://riskscope-api.onrender.com/health` (checked every `3 minutes`, email alerts enabled; verified **`Up`**, `0` incidents, Europe response time ~14–24 ms). *Note:* On Render's free tier, periodic checks keep the service warm (avoiding cold starts) and count against monthly free instance hours.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── monitoring         <- Prometheus config/alerts, Grafana provisioning/dashboard, Locust load test
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for
│                         riskscope and configuration for tools like ruff
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
└── riskscope          <- Source code for use in this project.
    ├── __init__.py             <- Makes riskscope a Python module
    ├── config.py               <- Store useful variables and configuration
    ├── dataset.py              <- Scripts to download or generate data
    ├── features.py             <- Code to create features for modeling
    ├── modeling
    │   ├── __init__.py
    │   ├── predict.py          <- Code to run model inference with trained models
    │   └── train.py            <- Code to train models
    └── plots.py                <- Code to create visualizations
```

--------
