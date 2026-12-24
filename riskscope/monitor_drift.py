"""Data drift monitoring with Evidently (SEAES-CS2627, Milestone 6).

Compares processed training data (reference) against:
  1. Held-out test data (baseline: no drift expected).
  2. A simulated macroeconomic stress batch (drift expected on credit features).

Outputs:
  - reports/evidently_drift_report.html (interactive report for the stress scenario)
  - reports/evidently_drift_summary.json (pass/fail summary for both scenarios)
"""

import argparse
import json
from pathlib import Path
import sys

from evidently import Report
from evidently.presets import DataDriftPreset
import pandas as pd

from riskscope.config import PROCESSED_DATA_DIR, REPORTS_DIR


def simulate_credit_stress_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Apply realistic macroeconomic stress shifts to detect data drift."""
    drifted = df.copy()
    if "Interest" in drifted.columns:
        drifted["Interest"] = drifted["Interest"] * 1.45 + 10.0
    if "IncomeTotal" in drifted.columns:
        drifted["IncomeTotal"] = drifted["IncomeTotal"] * 0.70
    if "DebtToIncome" in drifted.columns:
        drifted["DebtToIncome"] = drifted["DebtToIncome"] * 1.35 + 8.0
    if "FreeCash" in drifted.columns:
        drifted["FreeCash"] = drifted["FreeCash"] - 400.0
    if "AppliedAmount" in drifted.columns:
        drifted["AppliedAmount"] = drifted["AppliedAmount"] * 1.25
    return drifted


def run_drift_check(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    html_path: Path | None = None,
) -> dict:
    """Run Evidently DataDriftPreset with pass/fail tests and summarize results."""
    report = Report([DataDriftPreset()], include_tests=True)
    evaluation = report.run(current_data=current, reference_data=reference)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        evaluation.save_html(str(html_path))

    payload = json.loads(evaluation.json())
    tests = payload.get("tests", [])
    failed = [t.get("name", "unknown") for t in tests if t.get("status") == "FAIL"]
    passed_count = len(tests) - len(failed)

    drifted_columns_share = None
    drifted_columns_count = None
    for metric in payload.get("metrics", []):
        value = metric.get("value")
        if isinstance(value, dict) and "share" in value and "count" in value:
            drifted_columns_share = round(float(value["share"]), 4)
            drifted_columns_count = int(value["count"])
            break

    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "columns_checked": len(reference.columns),
        "drifted_columns_count": drifted_columns_count,
        "drifted_columns_share": drifted_columns_share,
        "tests_total": len(tests),
        "tests_passed": passed_count,
        "tests_failed": failed,
        "passed": len(failed) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently data drift checks for RiskScope.")
    parser.add_argument("--sample-size", type=int, default=5000, help="Rows sampled per split.")
    parser.add_argument("--random-state", type=int, default=42, help="Sampling seed.")
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with status 1 if baseline drift tests fail.",
    )
    args = parser.parse_args()

    train_path = PROCESSED_DATA_DIR / "train.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    train_df = pd.read_csv(train_path).drop(columns=["target"], errors="ignore")
    test_df = pd.read_csv(test_path).drop(columns=["target"], errors="ignore")

    n_ref = min(args.sample_size, len(train_df))
    n_cur = min(args.sample_size, len(test_df))
    reference = train_df.sample(n=n_ref, random_state=args.random_state).reset_index(drop=True)
    baseline_current = test_df.sample(n=n_cur, random_state=args.random_state).reset_index(
        drop=True
    )
    stress_current = simulate_credit_stress_drift(baseline_current)

    baseline_summary = run_drift_check(reference, baseline_current)
    html_report_path = REPORTS_DIR / "evidently_drift_report.html"
    stress_summary = run_drift_check(reference, stress_current, html_path=html_report_path)

    summary = {
        "tool": "evidently",
        "preset": "DataDriftPreset",
        "method_note": (
            f"Sample size {n_ref} > 1,000 triggers distance-based drift detection "
            "(normed Wasserstein for numerical, Jensen-Shannon for categorical; threshold >= 0.1)."
            if n_ref > 1000
            else (
                f"Sample size {n_ref} <= 1,000 triggers statistical tests "
                "(KS, chi-squared, Z-test; p-value <= 0.05)."
            )
        ),
        "baseline_train_vs_test": baseline_summary,
        "simulated_credit_stress": stress_summary,
        "html_report": str(html_report_path.relative_to(REPORTS_DIR.parent)).replace("\\", "/"),
    }

    summary_path = REPORTS_DIR / "evidently_drift_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Baseline (train vs test): "
        f"{baseline_summary['tests_passed']}/{baseline_summary['tests_total']} tests passed "
        f"(failed: {baseline_summary['tests_failed']})"
    )
    print(
        f"Simulated credit stress:  "
        f"{stress_summary['tests_passed']}/{stress_summary['tests_total']} tests passed "
        f"(failed: {stress_summary['tests_failed']})"
    )
    print(f"Saved HTML report: {html_report_path}")
    print(f"Saved JSON summary: {summary_path}")

    if args.fail_on_drift and not baseline_summary["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
