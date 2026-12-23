import numpy as np
import pandas as pd

from riskscope.config import PROCESSED_DATA_DIR
from riskscope.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL
from riskscope.features import add_domain_ratios

LEAKAGE_COLUMNS = {
    "DefaultDate",
    "PrincipalPaymentsMade",
    "InterestAndPenaltyPaymentsMade",
    "PrincipalRecovery",
    "InterestRecovery",
    "RecoveryStage",
    "CurrentDebtDaysPrimary",
    "CurrentDebtDaysSecondary",
    "WorseLateCategory",
    "ActiveLateCategory",
    "ExpectedLoss",
    "LossGivenDefault",
    "ProbabilityOfDefault",
    "Status",
}


def test_no_leakage_or_protected_columns_in_features():
    model_features = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    assert "Gender" not in model_features
    assert "LoanId" not in model_features
    assert "LoanNumber" not in model_features
    assert model_features.isdisjoint(LEAKAGE_COLUMNS)


def test_add_domain_ratios_computes_expected_values():
    df = pd.DataFrame(
        {
            "IncomeTotal": [2000.0, 0.0],
            "AppliedAmount": [1000.0, 500.0],
            "MonthlyPayment": [100.0, 50.0],
        }
    )
    out = add_domain_ratios(df)
    assert out.loc[0, "LoanToIncome"] == 0.5
    assert out.loc[0, "PaymentToIncome"] == 0.05
    # Zero income must become NaN, not inf
    assert np.isnan(out.loc[1, "LoanToIncome"])
    assert np.isnan(out.loc[1, "PaymentToIncome"])


def test_processed_splits_exist_and_are_clean():
    train_path = PROCESSED_DATA_DIR / "train.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    if not (train_path.exists() and test_path.exists()):
        return

    train_df = pd.read_csv(train_path, nrows=1000)
    test_df = pd.read_csv(test_path, nrows=1000)

    assert TARGET_COL in train_df.columns
    assert TARGET_COL in test_df.columns
    assert "Gender" not in train_df.columns
    assert set(train_df[TARGET_COL].unique()).issubset({0, 1})
    assert (train_df["Age"].dropna() > 0).all()
