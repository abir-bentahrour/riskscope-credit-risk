from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import typer

from riskscope.config import MODELS_DIR, PROCESSED_DATA_DIR
from riskscope.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL

app = typer.Typer()


def add_domain_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create shared origination-time financial ratios."""
    out = df.copy()
    income = pd.to_numeric(out["IncomeTotal"], errors="coerce").replace(0, np.nan)
    applied = pd.to_numeric(out["AppliedAmount"], errors="coerce")
    monthly = pd.to_numeric(out["MonthlyPayment"], errors="coerce")

    out["LoanToIncome"] = applied / income
    out["PaymentToIncome"] = monthly / income
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build reusable preprocessing pipeline shared across training and inference."""
    numeric_cols = NUMERIC_FEATURES + ["LoanToIncome", "PaymentToIncome"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


@app.command()
def main(
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv",
    output_dir: Path = PROCESSED_DATA_DIR,
    preprocessor_path: Path = MODELS_DIR / "preprocessor.joblib",
):
    """Fit preprocessor on train split and export model-ready feature matrices."""
    logger.info("Loading train and test splits...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    X_train_raw = add_domain_ratios(train_df.drop(columns=[TARGET_COL]))
    X_test_raw = add_domain_ratios(test_df.drop(columns=[TARGET_COL]))

    logger.info("Fitting shared ColumnTransformer preprocessor...")
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(X_train, output_dir / "X_train.joblib")
    joblib.dump(X_test, output_dir / "X_test.joblib")
    joblib.dump(y_train, output_dir / "y_train.joblib")
    joblib.dump(y_test, output_dir / "y_test.joblib")

    logger.success(
        f"Features saved: X_train={X_train.shape}, X_test={X_test.shape}, "
        f"preprocessor={preprocessor_path}"
    )


if __name__ == "__main__":
    app()
