
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "collection_analysis.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "collection_features.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

REQUIRED_COLUMNS = {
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

STATUS_VALUES = [
    "Observed",
    "Not sampled",
    "Technical missing",
]


# ============================================================
# 1. LOAD AND VALIDATE DATA
# ============================================================

def load_collection_data(file_path=INPUT_FILE):
    """Load and validate the processed collection dataset."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError(
            "Collection dataset is empty."
        )

    missing_columns = REQUIRED_COLUMNS.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return data


# ============================================================
# 2. DATA PREPARATION
# ============================================================

def prepare_collection_data(data):
    """Convert numeric fields and standardize sensor labels."""

    if data.empty:
        raise ValueError(
            "Cannot prepare an empty dataset."
        )

    missing_columns = REQUIRED_COLUMNS.difference(
        data.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    df = data.copy()

    for column in ["G_count", "D_count", "dpi"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["sensor"] = (
        df["sensor"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    for column in ["G_status", "D_status"]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    return df


# ============================================================
# 3. SAFE NUMERIC HELPERS
# ============================================================

def calculate_coefficient_of_variation(series):
    """
    Calculate coefficient of variation.

    Returns NaN when mean is zero or standard deviation
    cannot be calculated.
    """

    values = series.dropna()

    if len(values) < 2:
        return np.nan

    mean_value = values.mean()
    std_value = values.std(ddof=1)

    if pd.isna(mean_value) or np.isclose(mean_value, 0):
        return np.nan

    return std_value / abs(mean_value)


def calculate_temporal_slope(group, value_column):
    """
    Calculate the linear trend against DPI.

    Requires at least two valid observations at distinct DPI
    values. This is a descriptive collection trend, not
    a disease prediction.
    """

    temporal_data = group[
        ["dpi", value_column]
    ].dropna()

    if temporal_data.empty:
        return np.nan

    temporal_data = (
        temporal_data
        .groupby("dpi", as_index=False)[value_column]
        .sum(min_count=1)
        .sort_values("dpi")
    )

    if len(temporal_data) < 2:
        return np.nan

    if temporal_data["dpi"].nunique() < 2:
        return np.nan

    x = temporal_data["dpi"].to_numpy(dtype=float)

    y = temporal_data[value_column].to_numpy(dtype=float)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return np.nan

    slope = np.polyfit(x, y, 1)[0]

    return float(slope)


# ============================================================
# 4. CREATE ADVANCED COLLECTION FEATURES
# ============================================================

def create_collection_features(data):
    """
    Generate advanced per-pot, per-sensor features.

    Features include:
    - Collection statistics
    - Sampling quality
    - Temporal trends
    - Measurement variability
    - Combined measurement indicators

    Missing measurements are preserved and never
    automatically replaced with zero.
    """

    df = prepare_collection_data(data)

    group_columns = [
        "sensor",
        "pot",
    ]

    records = []

    grouped = df.groupby(
        group_columns,
        dropna=False,
        sort=True
    )

    for (sensor, pot), group in grouped:

        group = group.copy()

        total_measurements = len(group)

        # ----------------------------------------------------
        # BASIC MEASUREMENT VALUES
        # ----------------------------------------------------

        g_values = group["G_count"].dropna()

        d_values = group["D_count"].dropna()

        g_total = g_values.sum(min_count=1)

        d_total = d_values.sum(min_count=1)

        if pd.notna(g_total) and pd.notna(d_total):
            total_leaves = g_total + d_total

        elif pd.notna(g_total):
            total_leaves = g_total

        elif pd.notna(d_total):
            total_leaves = d_total

        else:
            total_leaves = np.nan

        # ----------------------------------------------------
        # SAMPLING STATUS COUNTS
        # ----------------------------------------------------

        g_observed = int(
            group["G_status"].eq("Observed").sum()
        )

        d_observed = int(
            group["D_status"].eq("Observed").sum()
        )

        g_not_sampled = int(
            group["G_status"].eq("Not sampled").sum()
        )

        d_not_sampled = int(
            group["D_status"].eq("Not sampled").sum()
        )

        g_technical_missing = int(
            group["G_status"].eq("Technical missing").sum()
        )

        d_technical_missing = int(
            group["D_status"].eq("Technical missing").sum()
        )

        observed_measurements = (
            g_observed + d_observed
        )

        possible_measurements = (
            total_measurements * 2
        )

        # ----------------------------------------------------
        # SAMPLING COVERAGE
        # ----------------------------------------------------

        sampling_coverage = (
            observed_measurements
            / possible_measurements
            * 100
            if possible_measurements > 0
            else np.nan
        )

        # ----------------------------------------------------
        # STATUS PERCENTAGES
        # ----------------------------------------------------

        def percentage(count):
            return (
                count / total_measurements * 100
                if total_measurements > 0
                else np.nan
            )

        # ----------------------------------------------------
        # DPI INFORMATION
        # ----------------------------------------------------

        valid_dpi = group["dpi"].dropna()

        unique_dpi = sorted(
            valid_dpi.unique()
        )

        total_sampling_days = len(unique_dpi)

        first_dpi = (
            valid_dpi.min()
            if not valid_dpi.empty
            else np.nan
        )

        last_dpi = (
            valid_dpi.max()
            if not valid_dpi.empty
            else np.nan
        )

        observation_duration = (
            last_dpi - first_dpi
            if pd.notna(first_dpi)
            and pd.notna(last_dpi)
            else np.nan
        )

        if len(unique_dpi) >= 2:

            dpi_gaps = np.diff(
                np.array(unique_dpi, dtype=float)
            )

            average_dpi_gap = float(
                np.mean(dpi_gaps)
            )

            maximum_dpi_gap = float(
                np.max(dpi_gaps)
            )

        else:

            average_dpi_gap = np.nan

            maximum_dpi_gap = np.nan

        # ----------------------------------------------------
        # STATISTICAL FEATURES
        # ----------------------------------------------------

        g_mean = g_values.mean()

        d_mean = d_values.mean()

        g_median = g_values.median()

        d_median = d_values.median()

        g_std = g_values.std(ddof=1)

        d_std = d_values.std(ddof=1)

        g_variance = g_values.var(ddof=1)

        d_variance = d_values.var(ddof=1)

        g_min = g_values.min()

        d_min = d_values.min()

        g_max = g_values.max()

        d_max = d_values.max()

        g_range = (
            g_max - g_min
            if len(g_values) > 0
            else np.nan
        )

        d_range = (
            d_max - d_min
            if len(d_values) > 0
            else np.nan
        )

        g_cv = calculate_coefficient_of_variation(
            g_values
        )

        d_cv = calculate_coefficient_of_variation(
            d_values
        )

        # ----------------------------------------------------
        # TEMPORAL TRENDS
        # ----------------------------------------------------

        g_temporal_slope = calculate_temporal_slope(
            group,
            "G_count"
        )

        d_temporal_slope = calculate_temporal_slope(
            group,
            "D_count"
        )

        # ----------------------------------------------------
        # COMBINED MEASUREMENT FEATURES
        # ----------------------------------------------------

        if (
            pd.notna(g_total)
            and pd.notna(d_total)
            and not np.isclose(d_total, 0)
        ):

            g_to_d_ratio = g_total / d_total

        else:

            g_to_d_ratio = np.nan

        if (
            pd.notna(total_leaves)
            and total_leaves > 0
            and pd.notna(g_total)
        ):

            g_measurement_share = (
                g_total / total_leaves * 100
            )

        else:

            g_measurement_share = np.nan

        if (
            pd.notna(total_leaves)
            and total_leaves > 0
            and pd.notna(d_total)
        ):

            d_measurement_share = (
                d_total / total_leaves * 100
            )

        else:

            d_measurement_share = np.nan

        # ----------------------------------------------------
        # METADATA
        # ----------------------------------------------------

        genotype_mode = group["genotype"].mode(
            dropna=True
        )

        treatment_mode = group["treatment"].mode(
            dropna=True
        )

        genotype = (
            genotype_mode.iloc[0]
            if not genotype_mode.empty
            else None
        )

        treatment = (
            treatment_mode.iloc[0]
            if not treatment_mode.empty
            else None
        )

        # ----------------------------------------------------
        # BUILD FEATURE RECORD
        # ----------------------------------------------------

        records.append({

            # Identification
            "sensor": sensor,
            "pot": pot,
            "genotype": genotype,
            "treatment": treatment,

            # Basic counts
            "total_sampling_days": total_sampling_days,
            "total_G_leaves": g_total,
            "total_D_leaves": d_total,
            "total_leaves": total_leaves,

            # Sampling status
            "G_observed_days": g_observed,
            "D_observed_days": d_observed,

            "G_not_sampled_days": g_not_sampled,
            "D_not_sampled_days": d_not_sampled,

            "G_technical_missing": g_technical_missing,
            "D_technical_missing": d_technical_missing,

            "observed_measurements": observed_measurements,
            "possible_measurements": possible_measurements,

            "sampling_coverage_percentage": round(
                sampling_coverage, 2
            ),

            # Sampling percentages
            "G_observed_percentage": round(
                percentage(g_observed), 2
            ),

            "D_observed_percentage": round(
                percentage(d_observed), 2
            ),

            "G_not_sampled_percentage": round(
                percentage(g_not_sampled), 2
            ),

            "D_not_sampled_percentage": round(
                percentage(d_not_sampled), 2
            ),

            "G_technical_missing_percentage": round(
                percentage(g_technical_missing), 2
            ),

            "D_technical_missing_percentage": round(
                percentage(d_technical_missing), 2
            ),

            # Statistical features
            "G_mean": g_mean,
            "D_mean": d_mean,

            "G_median": g_median,
            "D_median": d_median,

            "G_std": g_std,
            "D_std": d_std,

            "G_variance": g_variance,
            "D_variance": d_variance,

            "G_min": g_min,
            "D_min": d_min,

            "G_max": g_max,
            "D_max": d_max,

            "G_range": g_range,
            "D_range": d_range,

            "G_coefficient_of_variation": g_cv,
            "D_coefficient_of_variation": d_cv,

            # Temporal features
            "first_observation_dpi": first_dpi,
            "last_observation_dpi": last_dpi,

            "observation_duration": observation_duration,

            "average_dpi_gap": average_dpi_gap,
            "maximum_dpi_gap": maximum_dpi_gap,

            "G_temporal_slope": g_temporal_slope,
            "D_temporal_slope": d_temporal_slope,

            # Combined features
            "G_to_D_ratio": g_to_d_ratio,

            "G_measurement_share_percentage": (
                g_measurement_share
            ),

            "D_measurement_share_percentage": (
                d_measurement_share
            ),

        })

    features = pd.DataFrame(records)

    if features.empty:
        raise ValueError(
            "Feature generation produced no records."
        )

    return features


# ============================================================
# 5. SAVE COLLECTION FEATURES
# ============================================================

def save_collection_features(
    features,
    output_file=OUTPUT_FILE
):
    """Save generated features to CSV."""

    if features.empty:
        raise ValueError(
            "Cannot save an empty feature dataset."
        )

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        output_file,
        index=False
    )

    print(
        f"Collection features saved: {output_file}"
    )

    print(
        f"Total feature records: {len(features)}"
    )

    print(
        f"Total feature columns: {len(features.columns)}"
    )

    return output_file


# ============================================================
# 6. FEATURE QUALITY SUMMARY
# ============================================================

def create_feature_quality_report(features):
    """Create a report describing feature completeness."""

    if features.empty:
        raise ValueError(
            "Cannot analyze an empty feature dataset."
        )

    records = []

    for column in features.columns:

        values = features[column]

        missing_count = int(
            values.isna().sum()
        )

        records.append({

            "feature": column,

            "data_type": str(values.dtype),

            "total_records": len(values),

            "non_missing_count": (
                len(values) - missing_count
            ),

            "missing_count": missing_count,

            "missing_percentage": round(
                missing_count / len(values) * 100,
                2
            ),

            "unique_values": values.nunique(
                dropna=True
            ),

        })

    return pd.DataFrame(records)


# ============================================================
# 7. SAVE FEATURE QUALITY REPORT
# ============================================================

def save_feature_quality_report(
    features,
    output_file=None
):
    """Save feature completeness report."""

    if output_file is None:

        output_file = (
            REPORT_DIR
            / "feature_quality_report.csv"
        )

    report = create_feature_quality_report(
        features
    )

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        output_file,
        index=False
    )

    print(
        f"Feature quality report saved: {output_file}"
    )

    return output_file


# ============================================================
# 8. MAIN PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 60)

    print("TERRASPECTRA ADVANCED FEATURE ENGINEERING")

    print("=" * 60)

    # Load data
    print("\n[1/4] Loading collection data...")

    data = load_collection_data()

    print(
        f"Input records: {len(data)}"
    )

    # Generate features
    print("\n[2/4] Generating advanced features...")

    features = create_collection_features(
        data
    )

    # Save features
    print("\n[3/4] Saving feature dataset...")

    save_collection_features(
        features
    )

    # Quality report
    print("\n[4/4] Generating feature quality report...")

    save_feature_quality_report(
        features
    )

    # Summary
    print("\n" + "=" * 60)

    print("FEATURE ENGINEERING SUMMARY")

    print("=" * 60)

    print(
        f"Input records: {len(data)}"
    )

    print(
        f"Generated records: {len(features)}"
    )

    print(
        f"Generated features: {len(features.columns)}"
    )

    print("\nSensor distribution:")

    print(
        features["sensor"].value_counts()
    )

    print("\nSampling coverage:")

    print(
        features[
            "sampling_coverage_percentage"
        ].describe().round(2)
    )

    print("\nFeature quality:")

    print(
        create_feature_quality_report(
            features
        )[
            [
                "feature",
                "missing_percentage"
            ]
        ].to_string(index=False)
    )

    print("\nFeature engineering completed successfully.")

    print("=" * 60)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
