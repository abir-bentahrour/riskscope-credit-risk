import json
from pathlib import Path

import joblib
from loguru import logger
from scipy import sparse
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import typer

from riskscope.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

app = typer.Typer()


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "X_test.joblib",
    labels_path: Path = PROCESSED_DATA_DIR / "y_test.joblib",
    model_path: Path = MODELS_DIR / "model.joblib",
    metrics_path: Path = REPORTS_DIR / "metrics.json",
    threshold: float = 0.5,
):
    """Evaluate trained model on test set and export metrics JSON."""
    logger.info("Loading model and test set...")
    model = joblib.load(model_path)
    X_test = joblib.load(features_path)
    y_test = joblib.load(labels_path)

    if sparse.issparse(X_test) and model.__class__.__name__ == "HistGradientBoostingClassifier":
        X_test = X_test.toarray()

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "threshold": threshold,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.success(f"Evaluation metrics written to {metrics_path}: {metrics}")


if __name__ == "__main__":
    app()
