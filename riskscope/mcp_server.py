import json
from typing import Literal

from mcp.server.mcpserver import MCPServer

from riskscope.api import LoanApplication, predict
from riskscope.config import REPORTS_DIR

mcp = MCPServer("RiskScope Credit Risk")


@mcp.tool()
def assess_credit_risk(
    age: float,
    applied_amount: float,
    interest: float,
    loan_duration: float,
    monthly_payment: float,
    income_total: float,
    debt_to_income: float = 12.0,
    country: Literal["EE", "FI", "ES", "NL", "SK"] = "EE",
    employment_duration: str = "UpTo5Years",
    education: float = 4.0,
    home_ownership: float = 1.0,
    existing_liabilities: float = 1.0,
    liabilities_total: float = 300.0,
    free_cash: float = 1200.0,
    prev_loans: float = 1.0,
    prev_loans_amount: float = 1500.0,
    prev_repayments: float = 1500.0,
    new_credit_customer: bool = False,
) -> dict:
    """Estimate consumer loan default/late probability and return risk guidance."""
    application = LoanApplication(
        Age=age,
        AppliedAmount=applied_amount,
        Amount=applied_amount,
        Interest=interest,
        LoanDuration=loan_duration,
        MonthlyPayment=monthly_payment,
        IncomeTotal=income_total,
        ExistingLiabilities=existing_liabilities,
        LiabilitiesTotal=liabilities_total,
        RefinanceLiabilities=0.0,
        DebtToIncome=debt_to_income,
        FreeCash=free_cash,
        NoOfPreviousLoansBeforeLoan=prev_loans,
        AmountOfPreviousLoansBeforeLoan=prev_loans_amount,
        PreviousRepaymentsBeforeLoan=prev_repayments,
        PreviousEarlyRepaymentsCountBeforeLoan=0.0,
        Country=country,
        Education=education,
        EmploymentDurationCurrentEmployer=employment_duration,
        OccupationArea=1.0,
        HomeOwnershipType=home_ownership,
        VerificationType=4.0,
        NewCreditCustomer=new_credit_customer,
    )
    result = predict(application)
    return result.model_dump()


@mcp.tool()
def get_model_metrics() -> dict:
    """Return latest offline evaluation metrics for the active RiskScope model."""
    metrics_path = REPORTS_DIR / "metrics.json"
    with open(metrics_path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    mcp.run()
