from pathlib import Path

import joblib
from loguru import logger
import mlflow
import mlflow.sklearn
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import typer

from riskscope.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT

app = typer.Typer()


def evaluate_predictions(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Compute imbalance-aware classification and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "recall": round(float(recall_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
    }


@app.command()
def main(
    train_features_path: Path = PROCESSED_DATA_DIR / "X_train.joblib",
    train_labels_path: Path = PROCESSED_DATA_DIR / "y_train.joblib",
    test_features_path: Path = PROCESSED_DATA_DIR / "X_test.joblib",
    test_labels_path: Path = PROCESSED_DATA_DIR / "y_test.joblib",
    model_path: Path = MODELS_DIR / "model.joblib",
    tracking_uri: str = f"sqlite:///{(PROJ_ROOT / 'mlflow.db').as_posix()}",
    experiment_name: str = "riskscope-credit-risk",
    random_state: int = 42,
):
    """Train and compare multiple classifiers with MLflow tracking."""
    logger.info("Loading train and test feature matrices...")
    X_train = joblib.load(train_features_path)
    y_train = joblib.load(train_labels_path)
    X_test = joblib.load(test_features_path)
    y_test = joblib.load(test_labels_path)

    X_train_dense = X_train.toarray() if sparse.issparse(X_train) else X_train
    X_test_dense = X_test.toarray() if sparse.issparse(X_test) else X_test

    candidates = [
        (
            "logistic_regression",
            LogisticRegression(max_iter=1000, random_state=random_state),
            {"model_type": "LogisticRegression", "max_iter": 1000, "random_state": random_state},
            X_train,
            X_test,
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                n_jobs=-1,
                random_state=random_state,
            ),
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": 100,
                "max_depth": 12,
                "random_state": random_state,
            },
            X_train,
            X_test,
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.1,
                max_depth=8,
                random_state=random_state,
            ),
            {
                "model_type": "HistGradientBoostingClassifier",
                "max_iter": 150,
                "learning_rate": 0.1,
                "max_depth": 8,
                "random_state": random_state,
            },
            X_train_dense,
            X_test_dense,
        ),
    ]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    best_name = ""
    best_auc = -1.0
    best_model = None

    for run_name, model, params, X_tr, X_te in candidates:
        logger.info(f"Training & logging MLflow run: {run_name}...")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            model.fit(X_tr, y_train)
            y_prob = model.predict_proba(X_te)[:, 1]
            metrics = evaluate_predictions(y_test, y_prob)
            mlflow.log_metrics(metrics)

            input_example = X_te[:5].toarray() if sparse.issparse(X_te) else X_te[:5]
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=input_example,
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree",
                    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                ],
            )

            logger.info(f"{run_name} metrics: {metrics}")
            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = run_name
                best_model = model

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    logger.success(f"Best model '{best_name}' (ROC-AUC={best_auc:.4f}) saved to {model_path}.")


if __name__ == "__main__":
    app()
