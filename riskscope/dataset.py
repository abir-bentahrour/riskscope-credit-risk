from pathlib import Path

from loguru import logger
import pandas as pd
from sklearn.model_selection import train_test_split
import typer

from riskscope.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

# Origination-time features only (strict anti-data-leakage)
NUMERIC_FEATURES = [
    "Age",
    "AppliedAmount",
    "Amount",
    "Interest",
    "LoanDuration",
    "MonthlyPayment",
    "IncomeTotal",
    "ExistingLiabilities",
    "LiabilitiesTotal",
    "RefinanceLiabilities",
    "DebtToIncome",
    "FreeCash",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
]

CATEGORICAL_FEATURES = [
    "Country",
    "Education",
    "EmploymentDurationCurrentEmployer",
    "OccupationArea",
    "HomeOwnershipType",
    "VerificationType",
    "NewCreditCustomer",
]

# Retained only for offline fairness auditing, never used as model input
AUDIT_COLUMNS = ["Gender", "Country", "Age"]

TARGET_COL = "target"


@app.command()
def main(
    input_path: Path = RAW_DATA_DIR / "LoanData.csv",
    output_dir: Path = PROCESSED_DATA_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load Bondora LoanData, filter completed loans, and create stratified splits."""
    logger.info(f"Loading raw data from {input_path}...")
    use_cols = list(dict.fromkeys(NUMERIC_FEATURES + CATEGORICAL_FEATURES + AUDIT_COLUMNS + ["Status"]))
    df = pd.read_csv(input_path, usecols=use_cols, low_memory=False)

    # Keep only completed loans (Repaid -> 0, Late -> 1)
    df = df[df["Status"].isin(["Repaid", "Late"])].copy()
    df[TARGET_COL] = (df["Status"] == "Late").astype(int)

    # Clean known sentinel: Age == 0 represents missing age
    df.loc[df["Age"] <= 0, "Age"] = pd.NA

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    train_df, test_df = train_test_split(
        df[feature_cols + [TARGET_COL]],
        test_size=test_size,
        random_state=random_state,
        stratify=df[TARGET_COL],
    )

    audit_test_df = df.loc[test_df.index, AUDIT_COLUMNS + [TARGET_COL]].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    audit_path = output_dir / "audit_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    audit_test_df.to_csv(audit_path, index=False)

    logger.success(
        f"Prepared {len(train_df)} train rows and {len(test_df)} test rows "
        f"(default rate: {df[TARGET_COL].mean():.4f})."
    )


if __name__ == "__main__":
    app()
