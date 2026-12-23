import json
from pathlib import Path

import great_expectations as gx
from loguru import logger
import pandas as pd
import typer

from riskscope.config import PROCESSED_DATA_DIR, REPORTS_DIR
from riskscope.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL

app = typer.Typer()


def build_expectation_suite(context) -> object:
    """Create Great Expectations suite for processed Bondora loan splits."""
    suite_name = "riskscope_processed_suite"
    suite = gx.ExpectationSuite(name=suite_name)

    expected_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
    suite.add_expectation(
        gx.expectations.ExpectTableColumnsToMatchSet(column_set=expected_columns)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(column=TARGET_COL, value_set=[0, 1])
    )
    suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=TARGET_COL))
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="AppliedAmount")
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="AppliedAmount", min_value=0)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="Interest", min_value=0, max_value=300)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(column="Age", min_value=1, max_value=120)
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Country", value_set=["EE", "FI", "ES", "NL", "SK"]
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeBetween(
            column="LoanDuration", min_value=1, max_value=240
        )
    )
    return context.suites.add(suite)


def validate_dataframe(context, suite, name: str, df: pd.DataFrame) -> dict:
    """Run Great Expectations validation on a single DataFrame."""
    data_source = context.data_sources.add_pandas(name=f"pandas_{name}")
    data_asset = data_source.add_dataframe_asset(name=f"asset_{name}")
    batch_definition = data_asset.add_batch_definition_whole_dataframe(f"batch_{name}")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})
    result = batch.validate(suite)

    return {
        "dataset": name,
        "rows": len(df),
        "success": bool(result.success),
        "statistics": result.statistics,
        "failed_expectations": [
            {
                "expectation_type": r.expectation_config.type,
                "kwargs": r.expectation_config.kwargs,
            }
            for r in result.results
            if not r.success
        ],
    }


@app.command()
def main(
    train_path: Path = PROCESSED_DATA_DIR / "train.csv",
    test_path: Path = PROCESSED_DATA_DIR / "test.csv",
    report_path: Path = REPORTS_DIR / "data_validation.json",
):
    """Validate processed train and test datasets using Great Expectations."""
    context = gx.get_context(mode="ephemeral")
    suite = build_expectation_suite(context)

    results = []
    for name, path in [("train", train_path), ("test", test_path)]:
        logger.info(f"Validating {name} split from {path}...")
        df = pd.read_csv(path)
        res = validate_dataframe(context, suite, name, df)
        results.append(res)
        logger.info(
            f"{name}: success={res['success']}, "
            f"evaluated={res['statistics'].get('evaluated_expectations')}, "
            f"successful={res['statistics'].get('successful_expectations')}"
        )

    report = {
        "overall_success": all(r["success"] for r in results),
        "datasets": results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.success(f"Validation report written to {report_path} (success={report['overall_success']}).")
    if not report["overall_success"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
