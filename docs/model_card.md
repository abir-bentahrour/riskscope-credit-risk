# Model Card — RiskScope Credit Risk Model

> Structured following **Mitchell et al. (2019), *"Model Cards for Model Reporting"*** (9 sections).

---

## 1. Model Details
- **Model Name:** RiskScope Credit Risk Classifier (`HistGradientBoostingClassifier`)
- **Version:** `0.1.0`
- **Owner / Developers:** Abir Bentahrour (SEAES-CS2627, University of Bari Aldo Moro)
- **Model Type:** Supervised binary classification pipeline (`ColumnTransformer` preprocessor + `scikit-learn` `HistGradientBoostingClassifier`)
- **Hyperparameters:** `max_iter=150`, `learning_rate=0.1`, `max_depth=8`, `random_state=42`
- **License:** MIT (code); training data sourced from Bondora Public Reports.
- **Artifacts:** `models/preprocessor.joblib`, `models/model.joblib` (tracked via DVC; experiment logged in MLflow `riskscope-credit-risk`).

---

## 2. Intended Use
- **Primary Use:** Human-in-the-loop **decision-support** tool helping credit analysts estimate the probability that a new consumer loan application will experience late payment / default (`Status = Late`).
- **Interfaces:** FastAPI REST endpoint (`POST /predict`), Gradio interactive UI (`/gradio`), and MCP Server tool (`assess_credit_risk`).
- **Out-of-Scope Uses:**
  - **Not** intended for fully automated credit approval or denial without human review.
  - **Not** a production banking model or legal credit-scoring engine; built for academic/educational purposes.
  - **Not** validated for loan markets outside the 5 European countries present in the training data (`EE`, `FI`, `ES`, `NL`, `SK`).

---

## 3. Factors
- **Relevant Factors:**
  - Country (`EE`, `FI`, `ES`, `NL`, `SK`)
  - Gender (`0.0`, `1.0`, `2.0` — **excluded from training features**, kept only for offline fairness auditing)
  - Borrower financial profile (income, liabilities, debt-to-income, interest rate, prior loan history)
- **Evaluation Factors:** Disaggregated evaluation performed by `Gender` and `Country` on the held-out test set (`53,297` completed loans).

---

## 4. Metrics
Evaluation uses imbalance-aware classification and calibration metrics on the stratified test set (`53,297` loans, default/late rate `40.95%`, operating threshold `0.50`):

| Metric | Value | Notes |
|---|---:|---|
| **ROC-AUC** | **0.7670** | Ranking discrimination across thresholds |
| **PR-AUC** | **0.6681** | Average precision on the `Late` class |
| **F1-score** | **0.6259** | Harmonic mean of Precision and Recall |
| **Recall** | **0.6125** | Share of actual `Late` loans flagged |
| **Precision** | **0.6399** | Share of flagged loans that actually became `Late` |
| **Brier Score** | **0.1917** | Probability calibration quality (lower is better) |

### Comparison Against Baselines (MLflow)
| Model | ROC-AUC | PR-AUC | F1 | Brier Score |
|---|---:|---:|---:|---:|
| `logistic_regression` | 0.7165 | 0.5937 | 0.5343 | 0.2090 |
| `random_forest` | 0.7533 | 0.6491 | 0.5930 | 0.1981 |
| **`hist_gradient_boosting` (selected)** | **0.7670** | **0.6681** | **0.6259** | **0.1917** |

---

## 5. Evaluation Data
- **Source:** Stratified 20% holdout split (`test.csv`, `53,297` completed loans) from Bondora `LoanData.csv`, with `audit_test.csv` storing `Gender`, `Country`, and `Age` for offline fairness auditing.
- **Validation:** Verified with Great Expectations (`9/9` expectations passed in `reports/data_validation.json`) and integrity/drift checks (`reports/data_and_fairness_audit.json`).
- **Train/Test Drift:** All numeric features have `PSI < 0.0004` and `KS < 0.005`, confirming clean stratified splitting.

---

## 6. Training Data
- **Source:** Stratified 80% split (`train.csv`, `213,185` completed loans) from Bondora Public Reports (`2009–2024`).
- **Filtering:** Ongoing `Current` loans (`143,469`) excluded because final repayment outcome is unknown; post-origination leakage columns excluded.
- **See Also:** [Dataset Card](dataset_card.md).

---

## 7. Quantitative Analyses (Fairness Audit)

From `reports/data_and_fairness_audit.json` (threshold = `0.50`):

### By Gender (excluded from training features)
| Group | Count | Actual Late Rate | Predicted Flag Rate | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `0.0` | 30,817 | 0.4032 | 0.3719 | 0.5924 | 0.7686 |
| `1.0` | 19,468 | 0.3815 | 0.3518 | 0.5677 | 0.7591 |
| `2.0` | 3,003 | 0.6567 | 0.8601 | 0.9082 | 0.6656 |

- Groups `0.0` and `1.0` show similar ranking performance (`ROC-AUC` `0.7686` vs `0.7591`) and recall (`0.5924` vs `0.5677`).
- Group `2.0` (much smaller and higher base rate `65.67%`) has a higher flag rate (`86.01%`) and lower `ROC-AUC` (`0.6656`).

### By Country
| Country | Count | Actual Late Rate | Predicted Flag Rate | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `EE` (Estonia) | 25,473 | 0.3161 | 0.2006 | 0.4025 | 0.7726 |
| `FI` (Finland) | 21,547 | 0.4651 | 0.5099 | 0.6895 | 0.7329 |
| `ES` (Spain) | 5,811 | 0.6099 | 0.7871 | 0.8640 | 0.6702 |
| `NL` (Netherlands) | 405 | 0.5086 | 0.5506 | 0.7573 | 0.7771 |
| `SK` (Slovakia) | 61 | 0.0328 | 0.0000 | 0.0000 | 0.1949 |

- Performance is strongest on well-represented markets (`EE`, `FI`) and degrades sharply for `SK` (only `61` test records, `2` defaults).

---

## 8. Ethical Considerations
- **EU AI Act (Regulation EU 2024/1689):** Creditworthiness assessment is classified as **High-Risk AI**. RiskScope enforces human oversight (`Low`/`Medium`/`High` risk bands with manual escalation for `High` risk, never automated final denial).
- **Direct Discrimination Guardrail:** `Gender` is excluded from model training features; however, proxy correlations (e.g., `Country`, `IncomeTotal`, `Interest`) can still produce group disparities and must be monitored.
- **Label Nuance:** `Status = Late` indicates late payment according to Bondora's definition, not necessarily permanent unrecoverable default.

---

## 9. Caveats and Recommendations
- **Small-sample country limitation:** Do not rely on predictions for Slovakia (`SK`, `61` test rows) without additional data.
- **Temporal shift:** The dataset spans `2009–2024`; macroeconomic shifts (inflation, interest rates) can cause concept drift.
- **Recommendations before real-world use:** Perform temporal (out-of-time) validation, calibrate decision thresholds per country/business cost matrix, add local SHAP explanations in the API response, and establish continuous post-deployment monitoring (Milestone 6).
