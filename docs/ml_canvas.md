# Machine Learning Canvas v1.2 — RiskScope

- **Designed for:** RiskScope – Credit Risk Assessment (SE4AI 2026–2027)
- **Designed by:** Abir Bentahrour
- **Date:** 2026-12-15
- **Iteration:** 1

---

## Value Proposition
- **End beneficiary & pain points:** Loan officers and credit analysts who need to review many consumer loan applications quickly without missing risky borrowers or unfairly rejecting reliable ones.
- **Workflow & interfaces:** Integrates into the loan review workflow as a decision-support tool. Analysts submit an applicant's profile through a web API (`POST /predict`), an interactive Gradio form, or an MCP tool, and receive a default probability together with the main reasons behind the score.

## Prediction Task
- **Type of task:** Binary classification.
- **Entity:** An individual consumer loan application at the moment it is submitted.
- **Possible outcomes:** `0` = Repaid (59.05% of completed loans), `1` = Late / Default (40.95% of completed loans). Ongoing `Current` loans are excluded because their final outcome is not known yet.
- **When outcomes are observed:** At the end of the loan lifecycle, once the loan is fully repaid or enters late/default status.

## Decisions
- **Turning predictions into actions:** The predicted probability of default $P(\text{Late})$ maps to three review levels:
  - **Low risk** ($< 0.30$): standard approval check.
  - **Medium risk** ($0.30$ – $0.60$): analyst checks the top contributing factors (e.g., debt-to-income ratio, interest rate, income) and may ask for extra proof of income.
  - **High risk** ($\ge 0.60$): escalated for manual review by a senior underwriter. No application is rejected automatically without human review.

## Impact Simulation
- **Cost / gain of decisions:** Approving a loan that defaults costs the unpaid principal and interest (false negative), whereas rejecting a good borrower loses interest revenue (false positive). Missing a default is more costly than flagging a borderline case for human review.
- **Pre-deployment simulation data:** Stratified holdout test split from `LoanData.csv` (completed loans only).
- **Deployment criteria:** Higher ROC-AUC and PR-AUC than a simple baseline (Logistic Regression), well-calibrated probabilities (Brier score), and inference latency under 500 ms.
- **Fairness constraints:** `Gender` is excluded from training features and we check false-positive / false-negative rates across `Gender`, `Country`, and `Age` groups before deployment.

## Making Predictions
- **Batch or real time:** Real-time predictions for individual loan applications, plus offline batch scoring during evaluation.
- **Frequency:** On demand whenever an analyst reviews a new loan application.
- **Time budget:** Under 500 ms per request (preprocessing + model inference + local explanation).
- **Compute resources:** Single CPU container (FastAPI + scikit-learn/LightGBM pipeline).

## Data Sources
- **Source:** Public loan-level dataset `LoanData.csv` published by Bondora (`https://www.bondora.com/en/public-reports`), covering 409,951 European consumer loans across FI, EE, ES, NL, and SK (266,482 completed loans with `Status` in `{Repaid, Late}`).

## Data Collection
- **Initial set:** Historical CSV export (`LoanData.csv`, 97 columns) stored locally in `data/raw/` and versioned with DVC (excluded from Git).
- **Updating data:** Periodic snapshots of newly completed loans from Bondora public reports, tracked as new DVC versions so every dataset state stays reproducible.

## Features
- **Representations at prediction time:** Only information available at loan origination: loan terms (`AppliedAmount`, `Amount`, `Interest`, `LoanDuration`, `MonthlyPayment`), borrower finances (`IncomeTotal`, `ExistingLiabilities`, `LiabilitiesTotal`, `DebtToIncome`, `FreeCash`), profile (`Age`, `Country`, `Education`, `EmploymentDurationCurrentEmployer`, `OccupationArea`, `HomeOwnershipType`, `VerificationType`, `NewCreditCustomer`), and prior history (`NoOfPreviousLoansBeforeLoan`, `AmountOfPreviousLoansBeforeLoan`, `PreviousRepaymentsBeforeLoan`).
- **Transformations & exclusions:** Derived ratios (`AppliedAmount / IncomeTotal`, `MonthlyPayment / IncomeTotal`), imputation + scaling + one-hot encoding in a shared `ColumnTransformer`. Post-origination columns (`DefaultDate`, `PrincipalRecovery`, `WorseLateCategory`, etc.) and `Gender` are removed to avoid data leakage and direct gender bias.

## Building Models
- **Models in production:** One primary classification pipeline (e.g., gradient boosting / tree ensemble) tracked and versioned in MLflow.
- **Update schedule:** Retrained when a new snapshot of completed loans is added or when monitoring detects performance/data drift.
- **Training time & resources:** A few minutes on a standard multi-core CPU machine; experiments and artifacts tracked with MLflow and DagsHub.

## Monitoring
- **Metrics & KPIs:**
  - *Technical:* API availability (`/health`), p95 response time, HTTP error rate.
  - *Data & Model:* Feature distribution drift (`AppliedAmount`, `IncomeTotal`, `DebtToIncome`, `Interest`), prediction score drift, and High-Risk flag rate.
  - *Business / Fairness:* Periodic check of actual default rate on newly matured loans and parity across `Country` and `Gender`.
- **Review frequency:** Automated health/drift checks weekly; full model and fairness review monthly or quarterly.

---
*Based on Machine Learning Canvas v1.2 by Louis Dorard, Ph.D. (CC BY-SA 4.0, [ownml.co](https://www.ownml.co)).*
