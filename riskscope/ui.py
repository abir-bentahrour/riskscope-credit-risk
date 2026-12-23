import gradio as gr

from riskscope.api import LoanApplication, predict


def score_application(
    age: float,
    applied_amount: float,
    amount: float,
    interest: float,
    loan_duration: float,
    monthly_payment: float,
    income_total: float,
    existing_liabilities: float,
    liabilities_total: float,
    refinance_liabilities: float,
    debt_to_income: float,
    free_cash: float,
    prev_loans: float,
    prev_loans_amount: float,
    prev_repayments: float,
    prev_early_repayments: float,
    country: str,
    education: float,
    employment_duration: str,
    occupation_area: float,
    home_ownership: float,
    verification_type: float,
    new_credit_customer: bool,
) -> tuple[str, str, str]:
    application = LoanApplication(
        Age=age,
        AppliedAmount=applied_amount,
        Amount=amount,
        Interest=interest,
        LoanDuration=loan_duration,
        MonthlyPayment=monthly_payment,
        IncomeTotal=income_total,
        ExistingLiabilities=existing_liabilities,
        LiabilitiesTotal=liabilities_total,
        RefinanceLiabilities=refinance_liabilities,
        DebtToIncome=debt_to_income,
        FreeCash=free_cash,
        NoOfPreviousLoansBeforeLoan=prev_loans,
        AmountOfPreviousLoansBeforeLoan=prev_loans_amount,
        PreviousRepaymentsBeforeLoan=prev_repayments,
        PreviousEarlyRepaymentsCountBeforeLoan=prev_early_repayments,
        Country=country,
        Education=education,
        EmploymentDurationCurrentEmployer=employment_duration,
        OccupationArea=occupation_area,
        HomeOwnershipType=home_ownership,
        VerificationType=verification_type,
        NewCreditCustomer=new_credit_customer,
    )
    result = predict(application)
    prob_pct = f"{result.default_probability * 100:.1f}%"
    return prob_pct, result.risk_level, result.recommendation


def build_gradio_app() -> gr.Blocks:
    """Create interactive Gradio Blocks interface for RiskScope."""
    with gr.Blocks(title="RiskScope — Credit Risk Assessment") as demo:
        gr.Markdown(
            "# RiskScope — Credit Risk Assessment\n"
            "Decision-support interface powered by the Bondora-trained "
            "`HistGradientBoostingClassifier` (SEAES-CS2627). "
            "*Human-in-the-loop only — no automated final denial.*"
        )

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Loan Terms")
                applied_amount = gr.Number(label="Applied Amount (€)", value=3000)
                amount = gr.Number(label="Approved Amount (€)", value=3000)
                interest = gr.Slider(
                    label="Interest Rate (%)", minimum=0, maximum=150, step=0.5, value=18.5
                )
                loan_duration = gr.Slider(
                    label="Loan Duration (months)", minimum=1, maximum=120, step=1, value=36
                )
                monthly_payment = gr.Number(label="Monthly Payment (€)", value=108.5)

            with gr.Column():
                gr.Markdown("### Borrower Finances")
                income_total = gr.Number(label="Monthly Income Total (€)", value=2500)
                existing_liabilities = gr.Number(label="Existing Liabilities (count)", value=1)
                liabilities_total = gr.Number(label="Liabilities Total (€)", value=300)
                refinance_liabilities = gr.Number(label="Refinance Liabilities (count)", value=0)
                debt_to_income = gr.Number(label="Debt-to-Income (%)", value=12.0)
                free_cash = gr.Number(label="Free Cash (€)", value=1200.0)

            with gr.Column():
                gr.Markdown("### Applicant Profile & History")
                age = gr.Slider(label="Age", minimum=18, maximum=90, step=1, value=35)
                country = gr.Dropdown(
                    label="Country", choices=["EE", "FI", "ES", "NL", "SK"], value="EE"
                )
                education = gr.Number(label="Education Code (1-5)", value=4)
                employment_duration = gr.Dropdown(
                    label="Employment Duration",
                    choices=[
                        "MoreThan5Years",
                        "UpTo5Years",
                        "UpTo3Years",
                        "UpTo1Year",
                        "TrialPeriod",
                        "Retiree",
                    ],
                    value="UpTo5Years",
                )
                occupation_area = gr.Number(label="Occupation Area Code", value=1)
                home_ownership = gr.Number(label="Home Ownership Code", value=1)
                verification_type = gr.Number(label="Verification Type Code", value=4)
                new_credit_customer = gr.Checkbox(label="New Credit Customer", value=False)
                prev_loans = gr.Number(label="Previous Loans Count", value=1)
                prev_loans_amount = gr.Number(label="Previous Loans Amount (€)", value=1500)
                prev_repayments = gr.Number(label="Previous Repayments (€)", value=1500)
                prev_early_repayments = gr.Number(label="Previous Early Repayments Count", value=0)

        submit_btn = gr.Button("Assess Credit Risk", variant="primary")

        with gr.Row():
            out_prob = gr.Textbox(label="Estimated Default / Late Probability")
            out_risk = gr.Textbox(label="Risk Level")
            out_rec = gr.Textbox(label="Recommendation (Human-in-the-loop)")

        inputs = [
            age,
            applied_amount,
            amount,
            interest,
            loan_duration,
            monthly_payment,
            income_total,
            existing_liabilities,
            liabilities_total,
            refinance_liabilities,
            debt_to_income,
            free_cash,
            prev_loans,
            prev_loans_amount,
            prev_repayments,
            prev_early_repayments,
            country,
            education,
            employment_duration,
            occupation_area,
            home_ownership,
            verification_type,
            new_credit_customer,
        ]

        submit_btn.click(
            fn=score_application,
            inputs=inputs,
            outputs=[out_prob, out_risk, out_rec],
        )

        gr.Examples(
            label="Quick Demo Profiles (Oral Exam)",
            examples=[
                [
                    42,
                    2000,
                    2000,
                    10.0,
                    24,
                    92.0,
                    3800,
                    1,
                    250,
                    0,
                    8.0,
                    2100.0,
                    2,
                    4000,
                    4000,
                    1,
                    "EE",
                    5,
                    "MoreThan5Years",
                    1,
                    1,
                    4,
                    False,
                ],
                [
                    23,
                    6000,
                    6000,
                    55.0,
                    60,
                    270.0,
                    900,
                    5,
                    650,
                    2,
                    72.0,
                    -50.0,
                    0,
                    0,
                    0,
                    0,
                    "ES",
                    2,
                    "TrialPeriod",
                    10,
                    4,
                    1,
                    True,
                ],
            ],
            inputs=inputs,
        )

    return demo


if __name__ == "__main__":
    build_gradio_app().launch()
