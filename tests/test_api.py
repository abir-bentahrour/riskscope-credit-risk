from fastapi.testclient import TestClient
import pytest

from riskscope.api import app
from riskscope.config import MODELS_DIR

client = TestClient(app)
MODEL_ARTIFACTS_EXIST = (MODELS_DIR / "model.joblib").exists() and (
    MODELS_DIR / "preprocessor.joblib"
).exists()


def _valid_payload() -> dict:
    return {
        "Age": 35,
        "AppliedAmount": 3000,
        "Amount": 3000,
        "Interest": 18.5,
        "LoanDuration": 36,
        "MonthlyPayment": 108.5,
        "IncomeTotal": 2500,
        "ExistingLiabilities": 1,
        "LiabilitiesTotal": 300,
        "RefinanceLiabilities": 0,
        "DebtToIncome": 12.0,
        "FreeCash": 1200.0,
        "NoOfPreviousLoansBeforeLoan": 1,
        "AmountOfPreviousLoansBeforeLoan": 1500,
        "PreviousRepaymentsBeforeLoan": 1500,
        "PreviousEarlyRepaymentsCountBeforeLoan": 0,
        "Country": "EE",
        "Education": 4,
        "EmploymentDurationCurrentEmployer": "UpTo5Years",
        "OccupationArea": 1,
        "HomeOwnershipType": 1,
        "VerificationType": 4,
        "NewCreditCustomer": False,
    }


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metrics_endpoint_exposes_prometheus_metrics():
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "riskscope_http_requests_total" in response.text
    assert "riskscope_prediction_latency_seconds_bucket" in response.text
    assert "riskscope_in_flight_requests" in response.text


@pytest.mark.skipif(not MODEL_ARTIFACTS_EXIST, reason="DVC model artifacts not present in CI")
def test_predict_endpoint_returns_valid_response():
    response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["default_probability"] <= 1.0
    assert data["risk_level"] in {"Low", "Medium", "High"}
    assert "recommendation" in data
    assert data["model_version"] == "HistGradientBoostingClassifier"


def test_predict_rejects_invalid_country():
    payload = _valid_payload()
    payload["Country"] = "US"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_underage_applicant():
    payload = _valid_payload()
    payload["Age"] = 12
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
