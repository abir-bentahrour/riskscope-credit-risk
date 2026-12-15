# RiskScope – Explainable AI for Credit Risk Assessment

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Production-grade explainable ML component for credit default risk assessment using Home Credit Default Risk (SE4AI 2026-2027).

## Dataset & Access (No Redistribution)

This project uses `application_train.csv` from the **Home Credit Default Risk** dataset on Kaggle (`307,511` rows × `122` columns, binary target `TARGET`).

> [!IMPORTANT]
> Under the [Kaggle Competition Rules](https://www.kaggle.com/competitions/home-credit-default-risk/rules), competition data files must **not** be redistributed publicly. Accordingly, `data/` is excluded via `.gitignore`.

To reproduce locally:
1. Accept the competition rules at <https://www.kaggle.com/competitions/home-credit-default-risk/data>.
2. Download `application_train.csv` and place it at `data/raw/application_train.csv`.

## Course Milestones (SEAES-CS2627)

### Milestone 1 — Inception
- **Project structure & dependency management:** Standardized via Cookiecutter Data Science and `uv` ([pyproject.toml](pyproject.toml), [uv.lock](uv.lock), [riskscope/](riskscope/)).
- **Problem framing & ML Canvas:** Defined value proposition, imbalanced evaluation metrics (ROC-AUC, PR-AUC), feature/leakage/fairness boundaries, and EU AI Act High-Risk context in [docs/ml_canvas.md](docs/ml_canvas.md) ([PDF version](docs/ml_canvas.pdf)).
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
