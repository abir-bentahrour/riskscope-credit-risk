import math

import gradio as gr

from riskscope.api import LoanApplication, predict

COUNTRY_MAP = {
    "Estonia (EE)": "EE",
    "Finland (FI)": "FI",
    "Spain (ES)": "ES",
    "Netherlands (NL)": "NL",
    "Slovakia (SK)": "SK",
}

EMPLOYMENT_MAP = {
    "More than 5 years": "MoreThan5Years",
    "Up to 5 years": "UpTo5Years",
    "Up to 3 years": "UpTo3Years",
    "Up to 1 year": "UpTo1Year",
    "Trial period": "TrialPeriod",
    "Retiree": "Retiree",
}

EDUCATION_MAP = {
    "Primary": 1.0,
    "Basic": 2.0,
    "Vocational": 3.0,
    "Secondary": 4.0,
    "Higher / University": 5.0,
}

HOME_OWNERSHIP_MAP = {
    "Homeless / Other": 0.0,
    "Owner": 1.0,
    "Living with parents": 2.0,
    "Tenant (furnished)": 3.0,
    "Tenant (unfurnished)": 4.0,
    "Council house": 5.0,
    "Joint tenant": 6.0,
    "Joint ownership": 7.0,
    "Mortgage": 8.0,
}


def estimate_monthly_payment(amount: float, annual_rate_pct: float, months: float) -> float:
    """Estimate monthly loan payment using standard amortization formula."""
    if months <= 0:
        return 0.0
    r = (annual_rate_pct / 100.0) / 12.0
    if r == 0:
        return round(amount / months, 2)
    factor = math.pow(1 + r, months)
    return round(amount * (r * factor) / (factor - 1), 2)


def render_result_card(prob: float, risk_level: str, recommendation: str, model_name: str) -> str:
    pct = prob * 100
    palette = {
        "Low": ("#15803d", "#f0fdf4", "#bbf7d0", "LOW RISK"),
        "Medium": ("#b45309", "#fffbeb", "#fde68a", "MEDIUM RISK"),
        "High": ("#b91c1c", "#fef2f2", "#fecaca", "HIGH RISK"),
    }
    fg, bg, border, badge = palette[risk_level]
    return f"""
    <div style="border:1px solid {border}; background:{bg}; border-radius:12px; padding:20px; font-family:system-ui,sans-serif;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
        <span style="font-size:13px; color:#475569; font-weight:600;">ESTIMATED DEFAULT / LATE PROBABILITY</span>
        <span style="background:{fg}; color:white; font-size:12px; font-weight:700; padding:4px 10px; border-radius:999px;">{badge}</span>
      </div>
      <div style="font-size:40px; font-weight:800; color:{fg}; line-height:1.1; margin-bottom:10px;">{pct:.1f}%</div>
      <div style="width:100%; height:10px; background:#e2e8f0; border-radius:999px; overflow:hidden; margin-bottom:14px;">
        <div style="width:{min(max(pct, 1), 100):.1f}%; height:100%; background:{fg};"></div>
      </div>
      <div style="font-size:14px; color:#1e293b; margin-bottom:6px;"><strong>Recommended action:</strong> {recommendation}</div>
      <div style="font-size:12px; color:#64748b;">Model: {model_name} &middot; Human-in-the-loop decision support only</div>
    </div>
    """


def score_application(
    age: float,
    country_label: str,
    applied_amount: float,
    interest: float,
    loan_duration: float,
    income_total: float,
    debt_to_income: float,
    employment_label: str,
    education_label: str,
    home_label: str,
    existing_liabilities: float,
    liabilities_total: float,
    free_cash: float,
    prev_loans: float,
    prev_loans_amount: float,
    prev_repayments: float,
    new_credit_customer: bool,
) -> str:
    monthly_payment = estimate_monthly_payment(applied_amount, interest, loan_duration)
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
        Country=COUNTRY_MAP[country_label],
        Education=EDUCATION_MAP[education_label],
        EmploymentDurationCurrentEmployer=EMPLOYMENT_MAP[employment_label],
        OccupationArea=1.0,
        HomeOwnershipType=HOME_OWNERSHIP_MAP[home_label],
        VerificationType=4.0,
        NewCreditCustomer=new_credit_customer,
    )
    result = predict(application)
    return render_result_card(
        result.default_probability,
        result.risk_level,
        result.recommendation,
        result.model_version,
    )


def _low_risk_preset():
    return (
        42,
        "Estonia (EE)",
        2000,
        10.0,
        24,
        3800,
        8.0,
        "More than 5 years",
        "Higher / University",
        "Owner",
        1,
        250,
        2100,
        2,
        4000,
        4000,
        False,
    )


def _high_risk_preset():
    return (
        23,
        "Spain (ES)",
        6000,
        55.0,
        60,
        900,
        72.0,
        "Trial period",
        "Basic",
        "Tenant (unfurnished)",
        5,
        650,
        -50,
        0,
        0,
        0,
        True,
    )


def build_gradio_app() -> gr.Blocks:
    """Create clean, human-friendly Gradio interface for RiskScope."""
    with gr.Blocks(title="RiskScope — Credit Risk Assessment") as demo:
        gr.Markdown(
            "# RiskScope\n"
            "Credit default / late-payment risk assessment & decision support "
            "(Bondora European Loan Data · SEAES-CS2627)."
        )

        with gr.Row():
            low_btn = gr.Button("Load Low-Risk Example", variant="secondary", size="sm")
            high_btn = gr.Button("Load High-Risk Example", variant="secondary", size="sm")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Key Application Details")
                with gr.Row():
                    age = gr.Slider(label="Age", minimum=18, maximum=90, step=1, value=35)
                    country = gr.Dropdown(
                        label="Country",
                        choices=list(COUNTRY_MAP.keys()),
                        value="Estonia (EE)",
                    )
                with gr.Row():
                    applied_amount = gr.Number(label="Loan Amount (€)", value=3000)
                    loan_duration = gr.Slider(
                        label="Duration (months)", minimum=1, maximum=120, step=1, value=36
                    )
                with gr.Row():
                    interest = gr.Slider(
                        label="Interest Rate (%)", minimum=0, maximum=150, step=0.5, value=18.5
                    )
                    income_total = gr.Number(label="Monthly Income (€)", value=2500)
                with gr.Row():
                    debt_to_income = gr.Slider(
                        label="Debt-to-Income (%)", minimum=0, maximum=100, step=1, value=12
                    )
                    employment_duration = gr.Dropdown(
                        label="Employment Duration",
                        choices=list(EMPLOYMENT_MAP.keys()),
                        value="Up to 5 years",
                    )

                with gr.Accordion("Advanced applicant details (optional)", open=False):
                    with gr.Row():
                        education = gr.Dropdown(
                            label="Education",
                            choices=list(EDUCATION_MAP.keys()),
                            value="Secondary",
                        )
                        home_ownership = gr.Dropdown(
                            label="Home Ownership",
                            choices=list(HOME_OWNERSHIP_MAP.keys()),
                            value="Owner",
                        )
                    with gr.Row():
                        existing_liabilities = gr.Number(label="Existing Liabilities", value=1)
                        liabilities_total = gr.Number(label="Total Liabilities (€)", value=300)
                        free_cash = gr.Number(label="Free Cash (€)", value=1200)
                    with gr.Row():
                        prev_loans = gr.Number(label="Previous Loans", value=1)
                        prev_loans_amount = gr.Number(label="Previous Loans (€)", value=1500)
                        prev_repayments = gr.Number(label="Previous Repayments (€)", value=1500)
                    new_credit_customer = gr.Checkbox(label="New Credit Customer", value=False)

                submit_btn = gr.Button("Assess Credit Risk", variant="primary", size="lg")

            with gr.Column(scale=1):
                gr.Markdown("### Assessment Result")
                result_html = gr.HTML(
                    value=(
                        "<div style='border:1px dashed #cbd5e1; border-radius:12px; padding:28px; "
                        "text-align:center; color:#64748b; font-family:system-ui,sans-serif;'>"
                        "Fill in the applicant details or click an example preset, "
                        "then press <strong>Assess Credit Risk</strong>.</div>"
                    )
                )

        all_inputs = [
            age,
            country,
            applied_amount,
            interest,
            loan_duration,
            income_total,
            debt_to_income,
            employment_duration,
            education,
            home_ownership,
            existing_liabilities,
            liabilities_total,
            free_cash,
            prev_loans,
            prev_loans_amount,
            prev_repayments,
            new_credit_customer,
        ]

        low_btn.click(fn=_low_risk_preset, inputs=[], outputs=all_inputs)
        high_btn.click(fn=_high_risk_preset, inputs=[], outputs=all_inputs)
        submit_btn.click(fn=score_application, inputs=all_inputs, outputs=result_html)

    return demo


if __name__ == "__main__":
    build_gradio_app().launch()
