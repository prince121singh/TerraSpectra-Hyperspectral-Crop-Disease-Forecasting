from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

DEFAULT_INPUT = BASE_DIR / "data" / "processed" / "collection_analysis.csv"
DEFAULT_OUTPUT = BASE_DIR / "reports"


def analyze_missing_data(df):
    required = {
        "sensor", "pot", "genotype", "treatment", "dpi",
        "G_count", "D_count", "G_status", "D_status"
    }

    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    data = df.copy()

    measurement_columns = ["G_count", "D_count"]

    # 1. Column-wise missingness
    column_summary = pd.DataFrame({
        "column": data.columns,
        "total_records": len(data),
        "missing_count": [
            data[col].isna().sum() for col in data.columns
        ],
        "missing_percentage": [
            data[col].isna().mean() * 100 for col in data.columns
        ]
    })

    # 2. Row-wise missingness
    row_summary = data[
        ["sensor", "pot", "genotype", "treatment", "dpi"]
    ].copy()

    row_summary["missing_count"] = (
        data[measurement_columns].isna().sum(axis=1)
    )

    row_summary["missing_percentage"] = (
        data[measurement_columns].isna().mean(axis=1) * 100
    )

    row_summary["missing_pattern"] = (
        data[measurement_columns]
        .isna()
        .apply(
            lambda row: " + ".join(
                row.index[row].tolist()
            ) if row.any() else "No missing values",
            axis=1
        )
    )

    # 3. Missingness patterns
    pattern_summary = (
        row_summary["missing_pattern"]
        .value_counts()
        .rename_axis("missing_pattern")
        .reset_index(name="record_count")
    )

    pattern_summary["percentage"] = (
        pattern_summary["record_count"] / len(data) * 100
    )

    # 4. Status-based classification
    status_records = []

    for side in ["G", "D"]:
        count_column = f"{side}_count"
        status_column = f"{side}_status"

        grouped = (
            data.groupby(status_column, dropna=False)[count_column]
            .agg(
                total_records="size",
                missing_count=lambda x: x.isna().sum(),
                observed_count=lambda x: x.notna().sum()
            )
            .reset_index()
            .rename(columns={status_column: "status"})
        )

        grouped.insert(0, "side", side)
        status_records.append(grouped)

    status_summary = pd.concat(
        status_records,
        ignore_index=True
    )

    # 5. Status and missing-value consistency
    consistency_records = []

    for side in ["G", "D"]:
        count_column = f"{side}_count"
        status_column = f"{side}_status"

        expected_missing = (
            data[status_column] != "Observed"
        )

        actual_missing = data[count_column].isna()

        mismatch = expected_missing != actual_missing

        consistency_records.append({
            "side": side,
            "total_records": len(data),
            "mismatch_count": int(mismatch.sum()),
            "consistency_status": (
                "PASS" if not mismatch.any() else "CHECK"
            )
        })

    consistency_summary = pd.DataFrame(consistency_records)

    # 6. Sensor-wise missingness
    sensor_summary = (
        data.groupby("sensor")
        .agg(
            total_records=("sensor", "size"),
            G_missing=("G_count", lambda x: x.isna().sum()),
            D_missing=("D_count", lambda x: x.isna().sum())
        )
        .reset_index()
    )

    sensor_summary["G_missing_percentage"] = (
        sensor_summary["G_missing"]
        / sensor_summary["total_records"] * 100
    )

    sensor_summary["D_missing_percentage"] = (
        sensor_summary["D_missing"]
        / sensor_summary["total_records"] * 100
    )

    return {
        "column_summary": column_summary,
        "row_summary": row_summary,
        "pattern_summary": pattern_summary,
        "status_summary": status_summary,
        "consistency_summary": consistency_summary,
        "sensor_summary": sensor_summary
    }


def run_analysis(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT):
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    results = analyze_missing_data(df)

    output_dir.mkdir(parents=True, exist_ok=True)

    for name, report in results.items():
        report.to_csv(
            output_dir / f"missing_{name}.csv",
            index=False
        )

    print("\nMISSING DATA INTELLIGENCE REPORT")
    print("=" * 55)

    print(f"Total records: {len(df)}")

    print("\nCOLUMN-WISE MISSINGNESS")
    print(results["column_summary"].to_string(index=False))

    print("\nMISSINGNESS PATTERNS")
    print(results["pattern_summary"].to_string(index=False))

    print("\nSTATUS-WISE ANALYSIS")
    print(results["status_summary"].to_string(index=False))

    print("\nSTATUS CONSISTENCY VALIDATION")
    print(results["consistency_summary"].to_string(index=False))

    print("\nSENSOR-WISE ANALYSIS")
    print(results["sensor_summary"].to_string(index=False))

    print(f"\nReports saved in: {output_dir}")

    return results


if __name__ == "__main__":
    run_analysis()
