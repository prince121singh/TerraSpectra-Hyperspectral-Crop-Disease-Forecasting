from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "collection_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports"

SENSOR_REPORT = OUTPUT_DIR / "sensor_comparison.csv"
GENOTYPE_REPORT = OUTPUT_DIR / "genotype_analysis.csv"
TREATMENT_REPORT = OUTPUT_DIR / "treatment_analysis.csv"
QUALITY_REPORT = OUTPUT_DIR / "collection_quality_summary.csv"


def load_features(file_path=INPUT_FILE):
    """Load and validate engineered collection features."""

    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Feature file not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    required_columns = {
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "total_sampling_days",
        "total_G_leaves",
        "total_D_leaves",
        "total_leaves",
        "G_observed_days",
        "D_observed_days",
        "G_not_sampled_days",
        "D_not_sampled_days",
        "G_technical_missing",
        "D_technical_missing",
        "observed_measurements",
        "possible_measurements",
        "sampling_coverage_percentage",
        "first_observation_dpi",
        "last_observation_dpi",
    }

    missing = required_columns.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Feature dataset is empty.")

    return data


def validate_collection_integrity(data):
    """Validate structural and logical consistency of collection features."""

    required_columns = {
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "total_sampling_days",
        "total_G_leaves",
        "total_D_leaves",
        "total_leaves",
        "G_observed_days",
        "D_observed_days",
        "G_not_sampled_days",
        "D_not_sampled_days",
        "G_technical_missing",
        "D_technical_missing",
        "observed_measurements",
        "possible_measurements",
        "sampling_coverage_percentage",
        "first_observation_dpi",
        "last_observation_dpi",
    }

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    results = []

    def add_result(name, issue_count, details):
        results.append({
            "check": name,
            "status": "PASS" if issue_count == 0 else "FAIL",
            "issue_count": int(issue_count),
            "details": details,
        })

    # 1. Required column validation
    missing_columns = required_columns.difference(data.columns)

    add_result(
        "Required columns",
        len(missing_columns),
        (
            f"Missing columns: {sorted(missing_columns)}"
            if missing_columns
            else "All required columns are present."
        ),
    )

    if missing_columns:
        return pd.DataFrame(results)

    # 2. Empty dataset validation
    add_result(
        "Dataset availability",
        int(data.empty),
        (
            "Dataset contains records."
            if not data.empty
            else "Dataset is empty."
        ),
    )

    if data.empty:
        return pd.DataFrame(results)

    # 3. Missing value validation
    missing_values = int(
        data[list(required_columns)].isna().sum().sum()
    )

    add_result(
        "Missing values",
        missing_values,
        "Checks missing values across required columns.",
    )

    # 4. Category label validation
    category_columns = [
        "sensor",
        "genotype",
        "treatment",
    ]

    invalid_labels = 0

    for column in category_columns:
        invalid_labels += int(
            (
                data[column].isna()
                | data[column].astype("string").str.strip().eq("")
            ).sum()
        )

    add_result(
        "Category label validation",
        invalid_labels,
        "Sensor, genotype and treatment labels must not be blank.",
    )

    # 5. Duplicate sensor-pot validation
    duplicate_count = int(
        data.duplicated(
            subset=["sensor", "pot"]
        ).sum()
    )

    add_result(
        "Duplicate sensor-pot records",
        duplicate_count,
        "Each sensor-pot combination should be unique.",
    )

    # 6. Numeric validation
    numeric_columns = [
        "pot",
        "total_sampling_days",
        "total_G_leaves",
        "total_D_leaves",
        "total_leaves",
        "G_observed_days",
        "D_observed_days",
        "G_not_sampled_days",
        "D_not_sampled_days",
        "G_technical_missing",
        "D_technical_missing",
        "observed_measurements",
        "possible_measurements",
        "sampling_coverage_percentage",
        "first_observation_dpi",
        "last_observation_dpi",
    ]

    numeric_data = data[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    invalid_numeric_mask = (
        numeric_data.isna()
        | numeric_data.eq(float("inf"))
        | numeric_data.eq(float("-inf"))
    )

    invalid_numeric = int(
        invalid_numeric_mask.sum().sum()
    )

    add_result(
        "Numeric validity",
        invalid_numeric,
        "Checks numeric fields for invalid or non-finite values.",
    )

    # 7. Non-negative measurement validation
    nonnegative_columns = [
        "pot",
        "total_sampling_days",
        "total_G_leaves",
        "total_D_leaves",
        "total_leaves",
        "G_observed_days",
        "D_observed_days",
        "G_not_sampled_days",
        "D_not_sampled_days",
        "G_technical_missing",
        "D_technical_missing",
        "observed_measurements",
        "possible_measurements",
    ]

    negative_count = int(
        (numeric_data[nonnegative_columns] < 0)
        .sum()
        .sum()
    )

    add_result(
        "Non-negative measurements",
        negative_count,
        "Counts and measurement totals must not be negative.",
    )

    # 8. Coverage percentage validation
    invalid_coverage = int(
        (
            (numeric_data["sampling_coverage_percentage"] < 0)
            | (
                numeric_data["sampling_coverage_percentage"]
                > 100
            )
        ).sum()
    )

    add_result(
        "Coverage percentage range",
        invalid_coverage,
        "Sampling coverage must be between 0 and 100.",
    )

    # 9. Measurement consistency
    invalid_measurements = int(
        (
            numeric_data["observed_measurements"]
            > numeric_data["possible_measurements"]
        ).sum()
    )

    add_result(
        "Measurement consistency",
        invalid_measurements,
        "Observed measurements cannot exceed possible measurements.",
    )

    # 10. Leaf total consistency
    invalid_leaf_totals = int(
        (
            numeric_data["total_leaves"]
            != (
                numeric_data["total_G_leaves"]
                + numeric_data["total_D_leaves"]
            )
        ).sum()
    )

    add_result(
        "Leaf total consistency",
        invalid_leaf_totals,
        "Total leaves must equal G leaves plus D leaves.",
    )

    # 11. Observation day consistency
    invalid_G_days = int(
        (
            numeric_data["G_observed_days"]
            + numeric_data["G_not_sampled_days"]
            + numeric_data["G_technical_missing"]
            != numeric_data["total_sampling_days"]
        ).sum()
    )

    invalid_D_days = int(
        (
            numeric_data["D_observed_days"]
            + numeric_data["D_not_sampled_days"]
            + numeric_data["D_technical_missing"]
            != numeric_data["total_sampling_days"]
        ).sum()
    )

    add_result(
        "Observation day consistency",
        invalid_G_days + invalid_D_days,
        "G and D observation categories must sum to total sampling days.",
    )

    # 12. Observation date range validation
    invalid_observation_range = int(
        (
            numeric_data["first_observation_dpi"]
            > numeric_data["last_observation_dpi"]
        ).sum()
    )

    add_result(
        "Observation date range",
        invalid_observation_range,
        "First observation DPI cannot exceed last observation DPI.",
    )

    return pd.DataFrame(results)


def analyze_sensor_performance(data):
    """Generate detailed sensor-wise statistical analysis."""

    result = (
        data.groupby("sensor")
        .agg(
            total_pots=("pot", "nunique"),
            total_leaves=("total_leaves", "sum"),
            average_sampling_coverage=(
                "sampling_coverage_percentage",
                "mean",
            ),
            observed_measurements=("observed_measurements", "sum"),
            possible_measurements=("possible_measurements", "sum"),
            unique_genotypes=("genotype", "nunique"),
            unique_treatments=("treatment", "nunique"),
            G_technical_missing=("G_technical_missing", "sum"),
            D_technical_missing=("D_technical_missing", "sum"),
        )
        .reset_index()
    )

    result["overall_coverage_percentage"] = (
        result["observed_measurements"]
        / result["possible_measurements"].replace(0, pd.NA)
        * 100
    ).round(2)

    result["average_sampling_coverage"] = (
        result["average_sampling_coverage"].round(2)
    )

    # Separate G and D observation coverage
    if {
        "total_sampling_days",
        "G_observed_days",
        "D_observed_days",
    }.issubset(data.columns):

        observation_summary = (
            data.groupby("sensor")
            .agg(
                total_sampling_days=("total_sampling_days", "sum"),
                G_observed_days=("G_observed_days", "sum"),
                D_observed_days=("D_observed_days", "sum"),
            )
            .reset_index()
        )

        result = result.merge(
            observation_summary,
            on="sensor",
            how="left",
        )

        denominator = (
            result["total_sampling_days"].replace(0, pd.NA)
        )

        result["G_observation_coverage_percentage"] = (
            result["G_observed_days"] / denominator * 100
        ).round(2)

        result["D_observation_coverage_percentage"] = (
            result["D_observed_days"] / denominator * 100
        ).round(2)

    return result


def analyze_genotypes(data):
    """Generate genotype-wise collection statistics."""

    return (
        data.groupby("genotype")
        .agg(
            total_pots=("pot", "nunique"),
            total_leaves=("total_leaves", "sum"),
            average_sampling_coverage=(
                "sampling_coverage_percentage",
                "mean",
            ),
        )
        .reset_index()
        .round(2)
    )


def analyze_treatments(data):
    """Compare collection statistics by treatment group."""

    return (
        data.groupby("treatment")
        .agg(
            total_pots=("pot", "nunique"),
            total_leaves=("total_leaves", "sum"),
            average_sampling_coverage=(
                "sampling_coverage_percentage",
                "mean",
            ),
        )
        .reset_index()
        .round(2)
    )


def generate_quality_summary(data):
    """Calculate collection-level data quality indicators."""

    total_records = len(data)

    duplicate_records = int(
        data.duplicated(
            subset=["sensor", "pot"]
        ).sum()
    )

    technical_missing = int(
        data["G_technical_missing"].sum()
        + data["D_technical_missing"].sum()
    )

    total_possible = int(
        data["possible_measurements"].sum()
    )

    total_observed = int(
        data["observed_measurements"].sum()
    )

    coverage = (
        total_observed / total_possible * 100
        if total_possible
        else 0
    )

    return pd.DataFrame([{
        "total_records": total_records,
        "duplicate_sensor_pot_records": duplicate_records,
        "technical_missing_measurements": technical_missing,
        "observed_measurements": total_observed,
        "possible_measurements": total_possible,
        "overall_sampling_coverage_percentage": round(
            coverage, 2
        ),
        "unique_sensors": data["sensor"].nunique(),
        "unique_genotypes": data["genotype"].nunique(),
        "unique_treatments": data["treatment"].nunique(),
    }])


def save_reports(reports, output_dir=OUTPUT_DIR):
    """Save all analysis reports as CSV files."""

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    filenames = {
        "sensor": "sensor_comparison.csv",
        "genotype": "genotype_analysis.csv",
        "treatment": "treatment_analysis.csv",
        "quality": "collection_quality_summary.csv",
        "validation": "collection_integrity_report.csv",
    }

    for name, report in reports.items():

        if name not in filenames:
            raise ValueError(
                f"Unknown report type: {name}"
            )

        output_file = output_dir / filenames[name]

        report.to_csv(
            output_file,
            index=False,
        )

        print(f"Saved: {output_file}")


def main():
    print(
        "\nTERRASPECTRA ADVANCED COLLECTION QUALITY ANALYSIS"
    )
    print("=" * 60)

    data = load_features()

    # Run integrity validation
    validation_report = validate_collection_integrity(data)

    print("\nCOLLECTION INTEGRITY VALIDATION")
    print("=" * 60)
    print(validation_report.to_string(index=False))

    passed = int(
        (validation_report["status"] == "PASS").sum()
    )

    failed = int(
        (validation_report["status"] == "FAIL").sum()
    )

    print(f"\nValidation checks passed: {passed}")
    print(f"Validation checks failed: {failed}")

    reports = {
        "sensor": analyze_sensor_performance(data),
        "genotype": analyze_genotypes(data),
        "treatment": analyze_treatments(data),
        "quality": generate_quality_summary(data),
        "validation": validation_report,
    }

    save_reports(reports)

    print("\nCOLLECTION QUALITY SUMMARY")
    print("=" * 60)
    print(reports["quality"].to_string(index=False))

    print("\nADVANCED SENSOR COMPARISON")
    print("=" * 60)
    print(reports["sensor"].to_string(index=False))

    print("\nCollection quality analysis completed successfully.")


if __name__ == "__main__":
    main()