from functools import lru_cache
import os
from typing import Literal
import urllib.request

from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel, Field
from scipy import sparse

from riskscope.config import MODELS_DIR
from riskscope.features import add_domain_ratios

app = FastAPI(
    title="RiskScope API",
    description=(
        "Explainable ML decision-support API for consumer loan default risk assessment "
        "(Bondora dataset, SEAES-CS2627)."
    ),
    version="0.1.0",
)


class LoanApplication(BaseModel):
    """Origination-time input schema (no post-loan leakage, no protected Gender)."""

    Age: float = Field(..., ge=18, le=100, examples=[35])
    AppliedAmount: float = Field(..., gt=0, examples=[3000])
    Amount: float = Field(..., gt=0, examples=[3000])
    Interest: float = Field(..., ge=0, le=300, examples=[18.5])
    LoanDuration: float = Field(..., ge=1, le=240, examples=[36])
    MonthlyPayment: float = Field(..., ge=0, examples=[108.5])
    IncomeTotal: float = Field(..., gt=0, examples=[2500])
    ExistingLiabilities: float = Field(..., ge=0, examples=[1])
    LiabilitiesTotal: float = Field(..., ge=0, examples=[300])
    RefinanceLiabilities: float = Field(..., ge=0, examples=[0])
    DebtToIncome: float = Field(..., ge=0, examples=[12.0])
    FreeCash: float = Field(..., examples=[1200.0])
    NoOfPreviousLoansBeforeLoan: float = Field(..., ge=0, examples=[1])
    AmountOfPreviousLoansBeforeLoan: float = Field(..., ge=0, examples=[1500])
    PreviousRepaymentsBeforeLoan: float = Field(..., ge=0, examples=[1500])
    PreviousEarlyRepaymentsCountBeforeLoan: float = Field(..., ge=0, examples=[0])
    Country: Literal["EE", "FI", "ES", "NL", "SK"] = Field(..., examples=["EE"])
    Education: float = Field(..., examples=[4])
    EmploymentDurationCurrentEmployer: str = Field(..., examples=["UpTo5Years"])
    OccupationArea: float = Field(..., examples=[1])
    HomeOwnershipType: float = Field(..., examples=[1])
    VerificationType: float = Field(..., examples=[4])
    NewCreditCustomer: bool = Field(..., examples=[False])


class PredictionResponse(BaseModel):
    default_probability: float
    risk_level: Literal["Low", "Medium", "High"]
    recommendation: str
    model_version: str


def _ensure_model_artifacts() -> None:
    """Download model artifacts from MODEL_BASE_URL if missing (e.g., cloud deploys)."""
    base_url = os.getenv("MODEL_BASE_URL", "").rstrip("/")
    if not base_url:
        return
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("model.joblib", "preprocessor.joblib"):
        dest = MODELS_DIR / filename
        if not dest.exists():
            urllib.request.urlretrieve(f"{base_url}/{filename}", dest)


@lru_cache(maxsize=1)
def load_artifacts():
    """Load shared preprocessor and best trained model once per process."""
    _ensure_model_artifacts()
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "model.joblib")
    return preprocessor, model


def classify_risk(prob: float) -> tuple[Literal["Low", "Medium", "High"], str]:
    if prob < 0.30:
        return "Low", "Standard approval review."
    if prob < 0.60:
        return "Medium", "Analyst review recommended; inspect key risk drivers."
    return "High", "Escalate to senior underwriter for manual review (no auto-denial)."


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "riskscope-api"}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication) -> PredictionResponse:
    """Synchronous `def` endpoint so FastAPI runs CPU-bound inference in a threadpool."""
    preprocessor, model = load_artifacts()
    df = pd.DataFrame([application.model_dump()])
    X = preprocessor.transform(add_domain_ratios(df))
    if sparse.issparse(X) and model.__class__.__name__ == "HistGradientBoostingClassifier":
        X = X.toarray()

    prob = float(model.predict_proba(X)[0, 1])
    risk_level, recommendation = classify_risk(prob)
    return PredictionResponse(
        default_probability=round(prob, 4),
        risk_level=risk_level,
        recommendation=recommendation,
        model_version=model.__class__.__name__,
    )


def mount_ui(target_app: FastAPI) -> FastAPI:
    """Mount interactive Gradio demo UI at /gradio."""
    import gradio as gr

    from riskscope.ui import build_gradio_app

    return gr.mount_gradio_app(target_app, build_gradio_app(), path="/gradio")


mount_ui(app)
