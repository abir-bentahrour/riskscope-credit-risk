import json

import joblib
import pandas as pd
import pytest
from scipy import sparse

from riskscope.config import MODELS_DIR, REPORTS_DIR
from riskscope.features import add_domain_ratios

MODEL_ARTIFACTS_EXIST = (MODELS_DIR / "model.joblib").exists() and (
    MODELS_DIR / "preprocessor.joblib"
).exists()


def _make_sample_applicant(**overrides) -> pd.DataFrame:
    base = {
        "Age": 35.0,
        "AppliedAmount": 3000.0,
        "Amount": 3000.0,
        "Interest": 18.0,
        "LoanDuration": 36.0,
        "MonthlyPayment": 108.0,
        "IncomeTotal": 2500.0,
        "ExistingLiabilities": 1.0,
        "LiabilitiesTotal": 300.0,
        "RefinanceLiabilities": 0.0,
        "DebtToIncome": 12.0,
        "FreeCash": 1200.0,
        "NoOfPreviousLoansBeforeLoan": 1.0,
        "AmountOfPreviousLoansBeforeLoan": 1500.0,
        "PreviousRepaymentsBeforeLoan": 1500.0,
        "PreviousEarlyRepaymentsCountBeforeLoan": 0.0,
        "Country": "EE",
        "Education": 4.0,
        "EmploymentDurationCurrentEmployer": "UpTo5Years",
        "OccupationArea": 1.0,
        "HomeOwnershipType": 1.0,
        "VerificationType": 4.0,
        "NewCreditCustomer": False,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def _predict_default_prob(df: pd.DataFrame) -> float:
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "model.joblib")
    X = preprocessor.transform(add_domain_ratios(df))
    if sparse.issparse(X) and model.__class__.__name__ == "HistGradientBoostingClassifier":
        X = X.toarray()
    return float(model.predict_proba(X)[0, 1])


def test_metrics_meet_minimum_quality_bar():
    metrics_path = REPORTS_DIR / "metrics.json"
    assert metrics_path.exists()
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    assert metrics["roc_auc"] >= 0.70
    assert metrics["pr_auc"] >= 0.55
    assert metrics["brier_score"] <= 0.25


@pytest.mark.skipif(not MODEL_ARTIFACTS_EXIST, reason="DVC model artifacts not present in CI")
def test_behavioral_higher_interest_increases_or_preserves_risk():
    """Directional expectation: a much higher interest rate should not lower risk sharply."""
    low_interest = _make_sample_applicant(Interest=8.0)
    high_interest = _make_sample_applicant(Interest=60.0)

    p_low = _predict_default_prob(low_interest)
    p_high = _predict_default_prob(high_interest)

    assert 0.0 <= p_low <= 1.0
    assert 0.0 <= p_high <= 1.0
    assert p_high >= p_low


@pytest.mark.skipif(not MODEL_ARTIFACTS_EXIST, reason="DVC model artifacts not present in CI")
def test_behavioral_prediction_is_deterministic():
    applicant = _make_sample_applicant()
    assert _predict_default_prob(applicant) == _predict_default_prob(applicant)
