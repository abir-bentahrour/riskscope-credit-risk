# ML Canvas — RiskScope: Explainable AI for Credit Risk Assessment

> Based on the official **ML Canvas v1.2** framework (SEAES-CS2627, Milestone 1 — Inception).

---

## 1. Value Proposition
- **Problem:** Consumer lending platforms and financial institutions face significant default losses when approving high-risk loans, while rigid heuristic rules reject creditworthy borrowers.
- **Solution:** **RiskScope** is an explainable ML decision-support component that estimates a loan applicant's default probability ($P(\text{Status} = \text{Late} \mid x)$) at origination time and provides per-applicant SHAP feature attributions so a human loan officer can inspect the exact risk drivers.
- **End Users:** Credit risk analysts and loan officers reviewing individual applications (via FastAPI, MCP server tool, or interactive UI).
- **Regulatory Context (EU AI Act):** Creditworthiness assessment in Europe is classified as **High-Risk AI** under Regulation (EU) 2024/1689. RiskScope is explicitly designed as a **human-in-the-loop** decision-support tool, never an automated rejection system.

---

## 2. ML Task & Prediction
- **Task Type:** Supervised **Binary Classification** on completed loans (`Status` ∈ `{Repaid, Late}`; ongoing `Current` loans are excluded from training/evaluation).
- **Target Definition:**
  - `0` — `Repaid` (`157,358` completed loans, `59.05%`).
  - `1` — `Late` (`109,124` completed loans, `40.95%`).
- **Model Output:**
  - Calibrated default probability $P(\text{default} \mid x) \in [0, 1]$.
  - Risk band (`Low` / `Medium` / `High`) based on configurable decision thresholds.
  - Top local feature contributions (SHAP values) explaining each prediction.

---

## 3. Decisions
- **How predictions drive action:**
  - **Low Risk:** Standard fast-track review.
  - **Medium Risk:** Analyst inspects SHAP risk drivers (e.g., debt-to-income, interest rate, income, previous loans) and may request supporting documents.
  - **High Risk:** Senior underwriter manual review before any credit decision is issued.
- **Guardrail:** No automated final credit denial without human oversight.

---

## 4. Making Predictions
- **Serving Mode:** Real-time, single-application synchronous inference via:
  - FastAPI REST endpoint (`POST /predict`)
  - MCP Server tool (`@mcp.tool` for AI-agent integration)
  - Optional interactive UI (Gradio)
- **Latency Target:** $< 500\text{ ms}$ per single prediction (including SHAP explanation).
- **Throughput:** Low-to-medium (dozens of analyst queries per minute).

---

## 5. Offline Evaluation
- **Primary Metrics:**
  - **ROC-AUC** (overall ranking discrimination across thresholds).
  - **PR-AUC** (Average Precision on the `Late` class).
  - **Recall, Precision & F1-score** at the chosen operating threshold.
  - **Brier Score** (probability calibration quality).
- **Validation Strategy:** Stratified train/validation/test split (`random_state=42`) preserving the `59.05%` / `40.95%` class ratio.
- **Fairness Evaluation:** Disaggregated performance and flag rates across `Gender`, `Country` (`FI`, `EE`, `ES`, `NL`, `SK`), and `Age` groups documented in the Model Card.

---

## 6. Data Sources
- **Primary Dataset:** `LoanData.csv` from **Bondora Public Loan Reports** (`https://www.bondora.com/en/public-reports`).
- **Volume & Schema:** `409,951` total rows × `97` columns (`266,482` completed loans with `Status` ∈ `{Repaid, Late}`; `143,469` `Current` loans excluded).
- **Geographic Scope:** European consumer P2P loans across Finland (`FI`: `189,507`), Estonia (`EE`: `177,010`), Spain (`ES`: `31,111`), Netherlands (`NL`: `12,027`), and Slovakia (`SK`: `296`).
- **Reproducibility & Storage:** Raw CSV excluded from Git via `.gitignore` and versioned reproducibly with **DVC** in Milestone 2; public download source documented in `README.md`.

---

## 7. Features & Engineering
- **Origination-Time Input Features Only:**
  - **Loan terms:** `AppliedAmount`, `Amount`, `Interest`, `LoanDuration`, `MonthlyPayment`.
  - **Financial capacity:** `IncomeTotal`, `ExistingLiabilities`, `LiabilitiesTotal`, `RefinanceLiabilities`, `DebtToIncome`, `FreeCash`.
  - **Applicant profile:** `Age`, `Country`, `Education`, `EmploymentDurationCurrentEmployer`, `OccupationArea`, `HomeOwnershipType`, `VerificationType`, `NewCreditCustomer`.
  - **Credit history at origination:** `NoOfPreviousLoansBeforeLoan`, `AmountOfPreviousLoansBeforeLoan`, `PreviousRepaymentsBeforeLoan`, `PreviousEarlyRepaymentsCountBeforeLoan`.
  - **Engineered ratios:** Loan-to-income (`AppliedAmount / IncomeTotal`), monthly-payment-to-income (`MonthlyPayment / IncomeTotal`).
- **Strict Anti-Leakage & Fairness Exclusions:**
  - Drop identifiers (`LoanId`, `LoanNumber`) and post-origination leakage columns (`DefaultDate`, `PrincipalPaymentsMade`, `InterestAndPenaltyPaymentsMade`, `PrincipalRecovery`, `RecoveryStage`, `CurrentDebtDaysPrimary`, `WorseLateCategory`, `ActiveLateCategory`, `ExpectedLoss`, `LossGivenDefault`, `ProbabilityOfDefault`, `Rating`, etc.).
  - Exclude `Gender` from model training features to prevent direct gender discrimination (retained only for offline fairness auditing).
  - Shared preprocessing pipeline (`sklearn` `ColumnTransformer`) used identically at training and inference time to prevent training-serving skew.

---

## 8. Data Collection & Labeling
- **Origin:** Public historical loan dataset published by Bondora (European P2P lender).
- **Data Quality Risks:**
  - Mixed types and high missingness in country-specific credit bureau scores (`CreditScoreEsEquifaxRisk`, `CreditScoreFiAsiakasTietoRiskGrade`, etc.) and post-loan columns.
  - Temporal shift across origination years (`ListedOnUTC` / `LoanDate`).
- **Version Control:** Tracked reproducibly via **DVC** in Milestone 2.

---

## 9. Live Evaluation & Monitoring (Planned — Milestone 6)
- **Data Drift:** Monitor distribution shifts on `AppliedAmount`, `IncomeTotal`, `DebtToIncome`, `Interest`, `Age`, and `Country`.
- **Prediction Drift:** Monitor shifts in predicted default probability distribution and High-Risk flag rate over time.
- **Operational Health:** Track API availability (`/health`), p95 latency (`< 500 ms`), and HTTP error rates.
