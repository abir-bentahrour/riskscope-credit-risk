# RiskScope – Explainable AI for Credit Risk Assessment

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
