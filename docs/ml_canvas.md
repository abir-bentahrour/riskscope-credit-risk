# ML Canvas — RiskScope: Explainable AI for Credit Risk Assessment

> Based on the official **ML Canvas v1.2** framework (SEAES-CS2627, Milestone 1 — Inception).

---

## 1. Value Proposition
- **Problem:** Financial institutions face high default losses when approving high-risk loans, while overly strict rules reject creditworthy applicants—especially those with limited traditional credit history.
- **Solution:** **RiskScope** is an explainable ML decision-support component that estimates a loan applicant's probability of repayment difficulty (`TARGET = 1`) and provides per-applicant feature attributions (SHAP) so a human loan officer can inspect the key risk drivers.
- **End Users:** Credit risk analysts and loan officers reviewing individual applications (via REST API, interactive UI, or MCP-enabled AI assistant).
- **Regulatory Context (EU AI Act):** Creditworthiness assessment is classified as **High-Risk AI** under Regulation (EU) 2024/1689. RiskScope is explicitly designed as a **human-in-the-loop** decision-support tool, not an automated rejection system.

---

## 2. ML Task & Prediction
- **Task Type:** Supervised **Binary Classification**.
- **Target Variable (`TARGET`):**
  - `0` — Client repaid without specified payment difficulties (`91.93%` of records).
  - `1` — Client had payment difficulties (`8.07%` of records).
- **Model Output:**
  - Calibrated default probability $P(\text{default} \mid x) \in [0, 1]$.
  - Risk band (`Low` / `Medium` / `High`) based on configurable decision thresholds.
  - Top local feature contributions (SHAP values) explaining the prediction.

---

## 3. Decisions
- **How predictions drive action:**
  - **Low Risk:** Fast-track standard review.
  - **Medium Risk:** Analyst reviews top risk drivers (e.g., debt-to-income ratio, external credit scores) and may request supporting documents.
  - **High Risk:** Senior underwriter manual review before any credit decision is issued.
- **Constraint:** No automated final denial without human review.

---

## 4. Making Predictions
- **Serving Mode:** Real-time, single-application synchronous inference via:
  - FastAPI REST endpoint (`POST /predict`)
  - MCP Server tool (for AI-agent integration)
  - Optional interactive UI (Gradio)
- **Latency Target:** $< 500\text{ ms}$ per single prediction (including SHAP explanation).
- **Throughput:** Low-to-medium (dozens of analyst queries per minute).

---

## 5. Offline Evaluation
- **Class Imbalance:** `91.93%` (`0`) vs `8.07%` (`1`) — accuracy alone is misleading.
- **Primary Metrics:**
  - **ROC-AUC** (ranking quality across thresholds).
  - **PR-AUC** (Average Precision on the minority default class).
  - **Recall & F1-score** at the chosen operating threshold (balancing missed defaults vs. false rejections).
  - **Brier Score** (probability calibration quality).
- **Validation Strategy:** Stratified train/validation/test split (`random_state=42`) to preserve the `8.07%` positive class ratio.
- **Fairness Evaluation:** Disaggregated performance and approval/flag rates across sensitive groups (e.g., `CODE_GENDER`, age brackets) reported in the Model Card.

---

## 6. Data Sources
- **Primary Dataset:** `application_train.csv` from the **Home Credit Default Risk** competition on Kaggle (`https://www.kaggle.com/competitions/home-credit-default-risk/data`).
- **Volume & Schema:** `307,511` rows × `122` columns (`65` float64, `41` int64, `16` string/categorical; `67` columns contain missing values).
- **Licensing & Redistribution:** Governed by Kaggle Competition Rules, which prohibit redistributing competition CSV files. Therefore, `data/raw/` is excluded from Git (`.gitignore`) and users must download `application_train.csv` directly from Kaggle after accepting the competition terms.

---

## 7. Features & Engineering
- **Key Input Feature Groups:**
  - **Financial capacity:** `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`.
  - **Engineered domain ratios:** Credit-to-income (`AMT_CREDIT / AMT_INCOME_TOTAL`), annuity-to-income (`AMT_ANNUITY / AMT_INCOME_TOTAL`), credit-to-goods ratio, employment-to-age ratio.
  - **Applicant profile:** `DAYS_BIRTH` (age), `DAYS_EMPLOYED`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `OCCUPATION_TYPE`.
  - **External credit bureau scores:** `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`.
- **Exclusions & Leakage / Fairness Guards:**
  - Drop identifier `SK_ID_CURR`.
  - Exclude `CODE_GENDER` from model training features to prevent direct gender discrimination (kept only in offline fairness auditing).
  - Shared preprocessing pipeline (`sklearn` `ColumnTransformer` / custom transformer) used identically at training and inference time to prevent training-serving skew.

---

## 8. Data Collection & Labeling
- **Origin:** Historical consumer loan applications collected by Home Credit Group; labels (`TARGET`) reflect observed repayment behavior after loan origination.
- **Data Quality Risks:**
  - High missingness in housing/normalized building features and `EXT_SOURCE_1`.
  - Known anomaly in `DAYS_EMPLOYED` (`365243` used as sentinel for pensioners/unemployed) — must be cleaned explicitly in preprocessing.
- **Version Control:** Tracked reproducibly via **DVC** in Milestone 2.

---

## 9. Live Evaluation & Monitoring (Planned — Milestone 6)
- **Data Drift:** Monitor distribution shifts on key inputs (`EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_CREDIT`, `AMT_INCOME_TOTAL`, missingness rates).
- **Prediction Drift:** Monitor shifts in predicted default probability distribution and High-Risk flag rate.
- **Operational Metrics:** API uptime (`/health`), latency, and HTTP error rates.
