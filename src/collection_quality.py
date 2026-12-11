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
        raise FileNotFoundError(f"Feature file not found: {file_path}")

    data = pd.read_csv(file_path)

    required_columns = {
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "total_leaves",
        "sampling_coverage_percentage",
        "observed_measurements",
        "possible_measurements",
        "G_technical_missing",
        "D_technical_missing",
    }

    missing = required_columns.difference(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("Feature dataset is empty.")

    return data


def analyze_sensor_performance(data):
    """Generate detailed sensor-wise statistical analysis."""

    result = (
        data.groupby("sensor")
        .agg(
            total_pots=("pot", "nunique"),
            total_leaves=("total_leaves", "sum"),
            average_sampling_coverage=(
                "sampling_coverage_percentage", "mean"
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

    # Calculate separate G and D observation coverage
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

        denominator = result["total_sampling_days"].replace(0, pd.NA)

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
                "sampling_coverage_percentage", "mean"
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
                "sampling_coverage_percentage", "mean"
            ),
        )
        .reset_index()
        .round(2)
    )


def generate_quality_summary(data):
    """Calculate collection-level data quality indicators."""

    total_records = len(data)

    duplicate_records = int(
        data.duplicated(subset=["sensor", "pot"]).sum()
    )

    technical_missing = int(
        data["G_technical_missing"].sum()
        + data["D_technical_missing"].sum()
    )

    total_possible = int(data["possible_measurements"].sum())
    total_observed = int(data["observed_measurements"].sum())

    coverage = (
        total_observed / total_possible * 100
        if total_possible else 0
    )

    return pd.DataFrame([{
        "total_records": total_records,
        "duplicate_sensor_pot_records": duplicate_records,
        "technical_missing_measurements": technical_missing,
        "observed_measurements": total_observed,
        "possible_measurements": total_possible,
        "overall_sampling_coverage_percentage": round(coverage, 2),
        "unique_sensors": data["sensor"].nunique(),
        "unique_genotypes": data["genotype"].nunique(),
        "unique_treatments": data["treatment"].nunique(),
    }])


def save_reports(reports, output_dir=OUTPUT_DIR):
    """Save all analysis reports as CSV files."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filenames = {
        "sensor": "sensor_comparison.csv",
        "genotype": "genotype_analysis.csv",
        "treatment": "treatment_analysis.csv",
        "quality": "collection_quality_summary.csv",
    }

    for name, report in reports.items():
        output_file = output_dir / filenames[name]
        report.to_csv(output_file, index=False)
        print(f"Saved: {output_file}")


def main():
    print("\nTERRASPECTRA ADVANCED COLLECTION QUALITY ANALYSIS")
    print("=" * 55)

    data = load_features()

    reports = {
        "sensor": analyze_sensor_performance(data),
        "genotype": analyze_genotypes(data),
        "treatment": analyze_treatments(data),
        "quality": generate_quality_summary(data),
    }

    save_reports(reports)

    print("\nCOLLECTION QUALITY SUMMARY")
    print("=" * 55)
    print(reports["quality"].to_string(index=False))

    print("\nADVANCED SENSOR COMPARISON")
    print("=" * 55)
    print(reports["sensor"].to_string(index=False))

    print("\nCollection quality analysis completed successfully.")


if __name__ == "__main__":
    main()