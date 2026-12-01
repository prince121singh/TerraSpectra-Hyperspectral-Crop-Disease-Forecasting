from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "collection_analysis.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "collection_features.csv"


def load_collection_data(file_path=INPUT_FILE):
    """Load and validate the processed collection dataset."""

    if not Path(file_path).exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    data = pd.read_csv(file_path)

    required_columns = {
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "dpi",
        "G_count",
        "D_count",
        "G_status",
        "D_status",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("Collection dataset is empty.")

    return data


def create_collection_features(data):
    """Generate per-pot, per-sensor collection features."""

    if data.empty:
        raise ValueError("Cannot generate features from an empty dataset.")

    required_columns = {
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "dpi",
        "G_count",
        "D_count",
        "G_status",
        "D_status",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = data.copy()

    df["G_count"] = pd.to_numeric(df["G_count"], errors="coerce")
    df["D_count"] = pd.to_numeric(df["D_count"], errors="coerce")
    df["dpi"] = pd.to_numeric(df["dpi"], errors="coerce")

    group_columns = ["sensor", "pot"]

    records = []

    for (sensor, pot), group in df.groupby(group_columns, dropna=False):

        total_measurements = len(group)

        g_observed = group["G_status"].eq("Observed").sum()
        d_observed = group["D_status"].eq("Observed").sum()

        g_not_sampled = group["G_status"].eq("Not sampled").sum()
        d_not_sampled = group["D_status"].eq("Not sampled").sum()

        g_technical_missing = group["G_status"].eq(
            "Technical missing"
        ).sum()

        d_technical_missing = group["D_status"].eq(
            "Technical missing"
        ).sum()

        observed_measurements = g_observed + d_observed

        possible_measurements = total_measurements * 2

        sampling_coverage = (
            observed_measurements / possible_measurements * 100
            if possible_measurements
            else 0
        )

        records.append({
            "sensor": sensor,
            "pot": pot,
            "genotype": group["genotype"].mode().iloc[0]
            if not group["genotype"].mode().empty else None,
            "treatment": group["treatment"].mode().iloc[0]
            if not group["treatment"].mode().empty else None,

            "total_sampling_days": group["dpi"].nunique(),

            "total_G_leaves": group["G_count"].sum(),
            "total_D_leaves": group["D_count"].sum(),

            "total_leaves": (
                group["G_count"].sum(min_count=1)
                + group["D_count"].sum(min_count=1)
            ),

            "G_observed_days": int(g_observed),
            "D_observed_days": int(d_observed),

            "G_not_sampled_days": int(g_not_sampled),
            "D_not_sampled_days": int(d_not_sampled),

            "G_technical_missing": int(g_technical_missing),
            "D_technical_missing": int(d_technical_missing),

            "observed_measurements": int(observed_measurements),
            "possible_measurements": int(possible_measurements),

            "sampling_coverage_percentage": round(
                sampling_coverage, 2
            ),

            "first_observation_dpi": group["dpi"].min(),
            "last_observation_dpi": group["dpi"].max(),
        })

    features = pd.DataFrame(records)

    if features.empty:
        raise ValueError("Feature generation produced no records.")

    return features


def save_collection_features(features, output_file=OUTPUT_FILE):
    """Save generated features to CSV."""

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_file, index=False)

    print(f"Collection features saved: {output_file}")
    print(f"Total feature records: {len(features)}")

    return output_file


def main():
    print("\nTERRASPECTRA FEATURE ENGINEERING")
    print("=" * 45)

    data = load_collection_data()

    print(f"Input records: {len(data)}")

    features = create_collection_features(data)

    save_collection_features(features)

    print("\nFEATURE ENGINEERING SUMMARY")
    print("=" * 45)

    print(f"Generated records: {len(features)}")
    print(f"Generated features: {len(features.columns)}")

    print("\nSensor distribution:")
    print(features["sensor"].value_counts())

    print("\nSampling coverage:")
    print(
        features["sampling_coverage_percentage"].describe().round(2)
    )

    print("\nFeature engineering completed successfully.")


if __name__ == "__main__":
    main()