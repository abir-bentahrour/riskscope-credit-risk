from pathlib import Path

import joblib
from loguru import logger
from sklearn.linear_model import LogisticRegression
import typer

from riskscope.config import MODELS_DIR, PROCESSED_DATA_DIR

app = typer.Typer()


@app.command()
def main(
    features_path: Path = PROCESSED_DATA_DIR / "X_train.joblib",
    labels_path: Path = PROCESSED_DATA_DIR / "y_train.joblib",
    model_path: Path = MODELS_DIR / "model.joblib",
    max_iter: int = 1000,
    random_state: int = 42,
):
    """Train baseline Logistic Regression classifier."""
    logger.info(f"Loading training features from {features_path}...")
    X_train = joblib.load(features_path)
    y_train = joblib.load(labels_path)

    logger.info("Training Logistic Regression baseline...")
    model = LogisticRegression(max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    logger.success(f"Model saved to {model_path}.")


if __name__ == "__main__":
    app()
