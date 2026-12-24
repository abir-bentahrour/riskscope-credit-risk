import pytest

from riskscope.config import MODELS_DIR
from riskscope.mcp_server import assess_credit_risk, get_model_metrics, mcp

MODEL_ARTIFACTS_EXIST = (MODELS_DIR / "model.joblib").exists() and (
    MODELS_DIR / "preprocessor.joblib"
).exists()


def test_mcp_server_registers_tools():
    assert mcp.name == "RiskScope Credit Risk"


@pytest.mark.skipif(not MODEL_ARTIFACTS_EXIST, reason="DVC model artifacts not present in CI")
def test_assess_credit_risk_tool_returns_valid_dict():
    res = assess_credit_risk(
        age=35,
        applied_amount=3000,
        interest=18.5,
        loan_duration=36,
        monthly_payment=108.5,
        income_total=2500,
        debt_to_income=12.0,
        country="EE",
    )
    assert 0.0 <= res["default_probability"] <= 1.0
    assert res["risk_level"] in {"Low", "Medium", "High"}
    assert "recommendation" in res
    assert res["model_version"] == "HistGradientBoostingClassifier"


def test_get_model_metrics_tool():
    metrics = get_model_metrics()
    assert metrics["roc_auc"] >= 0.70
    assert "pr_auc" in metrics
    assert "brier_score" in metrics
