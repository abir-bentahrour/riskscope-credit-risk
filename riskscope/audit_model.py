import json
from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ks_2samp
from sklearn.metrics import recall_score, roc_auc_score
import typer

from riskscope.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from riskscope.dataset import NUMERIC_FEATURES, TARGET_COL

app = typer.Typer()


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between train and test arrays."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 2:
        return 0.0
    exp_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    act_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-6, None)
    act_pct = np.clip(act_pct, 1e-6, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_group_fairness(
    audit_df: pd.DataFrame, y_prob: np.ndarray, group_col: str, threshold: float = 0.5
) -> list[dict]:
    """Compute disaggregated default prediction metrics for fairness auditing."""
    df = audit_df.copy()
    df["y_prob"] = y_prob
    df["y_pred"] = (y_prob >= threshold).astype(int)
    rows = []
    for group_val, sub in df.groupby(group_col, dropna=False):
        if len(sub) < 50:
            continue
        label = "Unknown" if pd.isna(group_val) else str(group_val)
        y_true = sub[TARGET_COL].to_numpy()
        auc = float(roc_auc_score(y_true, sub["y_prob"])) if len(np.unique(y_true)) > 1 else None
        rows.append(
            {
                "group": label,
                "count": len(sub),
                "actual_default_rate": round(float(y_true.mean()), 4),
                "predicted_flag_rate": round(float(sub["y_pred"].mean()), 4),
                "recall": round(float(recall_score(y_true, sub["y_pred"], zero_division=0)), 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
            }
        )
    return rows


@app.command()
def main(
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv",
    audit_path: Path = PROCESSED_DATA_DIR / "audit_test.csv",
    X_test_path: Path = PROCESSED_DATA_DIR / "X_test.joblib",
    model_path: Path = MODELS_DIR / "model.joblib",
    report_path: Path = REPORTS_DIR / "data_and_fairness_audit.json",
    threshold: float = 0.5,
):
    """Run data integrity, train/test drift (KS/PSI), and fairness audit."""
    logger.info("Running data integrity and train/test drift checks...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    single_value_cols = [c for c in train_df.columns if train_df[c].nunique(dropna=False) <= 1]
    high_null_cols = {
        c: round(float(train_df[c].isna().mean()), 4)
        for c in train_df.columns
        if train_df[c].isna().mean() > 0.20
    }

    drift = {}
    for col in NUMERIC_FEATURES:
        tr_vals = pd.to_numeric(train_df[col], errors="coerce").to_numpy()
        te_vals = pd.to_numeric(test_df[col], errors="coerce").to_numpy()
        psi = compute_psi(tr_vals, te_vals)
        tr_clean = tr_vals[~np.isnan(tr_vals)]
        te_clean = te_vals[~np.isnan(te_vals)]
        ks_stat = float(ks_2samp(tr_clean, te_clean).statistic) if len(tr_clean) and len(te_clean) else 0.0
        drift[col] = {"psi": round(psi, 5), "ks_stat": round(ks_stat, 5)}

    logger.info("Running disaggregated fairness audit on audit_test.csv...")
    audit_df = pd.read_csv(audit_path)
    X_test = joblib.load(X_test_path)
    model = joblib.load(model_path)
    if sparse.issparse(X_test) and model.__class__.__name__ == "HistGradientBoostingClassifier":
        X_test = X_test.toarray()
    y_prob = model.predict_proba(X_test)[:, 1]

    report = {
        "integrity": {
            "single_value_columns": single_value_cols,
            "high_null_columns_gt_20pct": high_null_cols,
            "train_default_rate": round(float(train_df[TARGET_COL].mean()), 4),
            "test_default_rate": round(float(test_df[TARGET_COL].mean()), 4),
        },
        "train_test_drift": drift,
        "fairness_audit": {
            "threshold": threshold,
            "by_gender": compute_group_fairness(audit_df, y_prob, "Gender", threshold),
            "by_country": compute_group_fairness(audit_df, y_prob, "Country", threshold),
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.success(f"Audit report written to {report_path}.")


if __name__ == "__main__":
    app()
