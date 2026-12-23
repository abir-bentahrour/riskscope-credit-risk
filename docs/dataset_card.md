# Dataset Card — Bondora Public Loan Data (`LoanData.csv`)

---

## 1. Dataset Summary
- **Dataset Name:** Bondora Public Loan Reports (`LoanData.csv`)
- **Source:** <https://www.bondora.com/en/public-reports>
- **Domain:** European consumer peer-to-peer (P2P) lending
- **Time Span:** February 28, 2009 – August 22, 2024
- **Geography:** Estonia (`EE`), Finland (`FI`), Spain (`ES`), Netherlands (`NL`), Slovakia (`SK`)
- **Raw Size:** `409,951` rows × `97` columns (~229.7 MB)
- **Version Control:** Raw file excluded from Git via `.gitignore` and tracked via DVC ([data/raw/LoanData.csv.dvc](../data/raw/LoanData.csv.dvc), MD5 `43f219c090618b8a0de922b062bba1be`).

---

## 2. Target & Filtering
- **Original Label (`Status`):**
  - `Repaid`: `157,358` rows → mapped to `target = 0` (`59.05%` of completed loans)
  - `Late`: `109,124` rows → mapped to `target = 1` (`40.95%` of completed loans)
  - `Current`: `143,469` rows → **excluded** (loan outcome not yet finalized)
- **Filtered Dataset:** `266,482` completed loans split stratified 80/20:
  - `train.csv`: `213,185` rows (`target=1` rate `0.4095`)
  - `test.csv`: `53,297` rows (`target=1` rate `0.4095`)
  - `audit_test.csv`: `53,297` rows containing `Gender`, `Country`, `Age`, and `target` for offline fairness auditing.

---

## 3. Selected Features (Origination-Time Only)
To prevent **data leakage**, only features known at loan application/origination time are retained (`23` raw inputs + `2` engineered ratios):

- **Numeric (16):** `Age`, `AppliedAmount`, `Amount`, `Interest`, `LoanDuration`, `MonthlyPayment`, `IncomeTotal`, `ExistingLiabilities`, `LiabilitiesTotal`, `RefinanceLiabilities`, `DebtToIncome`, `FreeCash`, `NoOfPreviousLoansBeforeLoan`, `AmountOfPreviousLoansBeforeLoan`, `PreviousRepaymentsBeforeLoan`, `PreviousEarlyRepaymentsCountBeforeLoan`.
- **Engineered Ratios (2):** `LoanToIncome` (`AppliedAmount / IncomeTotal`), `PaymentToIncome` (`MonthlyPayment / IncomeTotal`) with division-by-zero guarded as `NaN`.
- **Categorical (7):** `Country`, `Education`, `EmploymentDurationCurrentEmployer`, `OccupationArea`, `HomeOwnershipType`, `VerificationType`, `NewCreditCustomer`.

### Excluded Columns
- **Identifiers:** `LoanId`, `LoanNumber`
- **Post-origination leakage:** `DefaultDate`, `PrincipalPaymentsMade`, `InterestAndPenaltyPaymentsMade`, `PrincipalRecovery`, `InterestRecovery`, `RecoveryStage`, `CurrentDebtDaysPrimary`, `CurrentDebtDaysSecondary`, `WorseLateCategory`, `ActiveLateCategory`, `ExpectedLoss`, `LossGivenDefault`, `ProbabilityOfDefault`, `Status`, `Rating`, etc.
- **Protected attribute:** `Gender` (excluded from model training, retained only in `audit_test.csv` for fairness evaluation).

---

## 4. Data Quality & Known Issues
- **Sentinel cleanup:** `Age <= 0` replaced with `NaN` during `prepare`.
- **Missingness:** `PreviousRepaymentsBeforeLoan` has `39.13%` missing values in `train.csv`; handled via median imputation inside the shared `ColumnTransformer`. Raw columns such as `LoanCancelled` (`98.9%` missing) and country-specific credit scores (`CreditScoreEsEquifaxRisk`, `95.4%` missing) are excluded.
- **Geographic imbalance:** `EE` (`127,878`) and `FI` (`106,970`) account for ~88% of completed loans, while `SK` has only `296` completed loans (`61` in test).
- **Automated validation:** `reports/data_validation.json` (Great Expectations: `9/9` passed on both `train.csv` and `test.csv`).

---

## 5. Limitations & Responsible Use
- `Late` means late payment under Bondora's reporting definition, not necessarily permanent write-off.
- Historical European P2P lending data may not generalize directly to traditional bank mortgages or other regions.
- Data is used strictly for academic/educational purposes within **SEAES-CS2627**.
