from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

INPUT_FILE = RAW_DIR / "Data_description.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

REQUIRED_COLUMNS = [
    "pot",
    "side",
    "leaf",
    "genotype",
    "treatment",
    "confidence"
]

DISEASE_MAPPING = {
    "infected": 1,
    "non-infected": 0,
    "non infected": 0,
    "noninfected": 0,
    "uninfected": 0,
    "healthy": 0,
    "control": 0
}


# ============================================================
# LOAD ANNOTATIONS
# ============================================================

def load_annotations():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Annotation file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE,
        sep=";",
        skiprows=2,
        encoding="cp1252",
        engine="python",
        usecols=range(6)
    )

    if data.empty:
        raise ValueError("Annotation dataset is empty.")

    if len(data.columns) != 6:
        raise ValueError(
            "Unexpected annotation dataset structure."
        )

    data.columns = REQUIRED_COLUMNS

    return data


# ============================================================
# CLEAN ANNOTATIONS
# ============================================================

def clean_annotations(data):

    data = data.copy()

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Normalize text columns
    for column in ["side", "genotype", "treatment"]:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
        )

    # Convert numeric columns
    for column in ["pot", "leaf", "confidence"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Normalize treatment labels
    normalized_treatment = (
        data["treatment"]
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.strip()
    )

    # Disease classification
    data["disease_label"] = (
        normalized_treatment
        .map(DISEASE_MAPPING)
        .astype("Int64")
    )

    print("\nANNOTATION CLEANING SUMMARY")
    print("-" * 45)

    print(f"Total records: {len(data)}")

    print(
        "Missing values:",
        int(data.isna().sum().sum())
    )

    print(
        "Duplicate annotations:",
        int(
            data.duplicated(
                subset=["pot", "side", "leaf"]
            ).sum()
        )
    )

    print("\nDisease distribution:")

    print(
        data["disease_label"]
        .value_counts(dropna=False)
    )

    unknown_treatments = sorted(
        normalized_treatment[
            ~normalized_treatment.isin(
                DISEASE_MAPPING.keys()
            )
        ]
        .dropna()
        .unique()
        .tolist()
    )

    if unknown_treatments:
        print(
            "\nUnknown treatment labels:",
            unknown_treatments
        )

    return data


# ============================================================
# ADVANCED ANNOTATION QUALITY ANALYSIS
# ============================================================

def analyze_annotation_quality(data):

    data = data.copy()

    total_records = len(data)

    if total_records == 0:
        raise ValueError(
            "Cannot analyze an empty dataset."
        )

    required_quality_columns = [
        "pot",
        "side",
        "leaf",
        "confidence",
        "disease_label"
    ]

    missing_columns = [
        column
        for column in required_quality_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing quality analysis columns: {missing_columns}"
        )

    # Duplicate analysis
    duplicate_count = int(
        data.duplicated(
            subset=["pot", "side", "leaf"]
        ).sum()
    )

    # Confidence validation
    confidence = pd.to_numeric(
        data["confidence"],
        errors="coerce"
    )

    valid_confidence = confidence.isin([1, 2])

    invalid_confidence_count = int(
        (
            confidence.notna()
            & ~valid_confidence
        ).sum()
    )

    missing_confidence_count = int(
        confidence.isna().sum()
    )

    # Unknown disease labels
    unknown_labels = int(
        data["disease_label"].isna().sum()
    )

    # Missing-value analysis
    total_missing = int(
        data.isna().sum().sum()
    )

    total_cells = (
        total_records * len(data.columns)
    )

    missing_percentage = round(
        (total_missing / total_cells) * 100,
        2
    ) if total_cells else 0

    # Project-defined quality indicator
    duplicate_percentage = (
        duplicate_count / total_records
    ) * 100

    invalid_percentage = (
        (invalid_confidence_count + unknown_labels)
        / total_records
    ) * 100

    quality_score = round(
        max(
            0,
            100 - duplicate_percentage - invalid_percentage
        ),
        2
    )

    report = {
        "total_records": total_records,
        "duplicate_annotations": duplicate_count,
        "invalid_confidence_values": invalid_confidence_count,
        "missing_confidence_values": missing_confidence_count,
        "unknown_disease_labels": unknown_labels,
        "total_missing_values": total_missing,
        "missing_percentage": missing_percentage,
        "annotation_quality_score": quality_score
    }

    return report


# ============================================================
# GENERATE DATA QUALITY REPORT
# ============================================================

def generate_quality_report(data):

    report = pd.DataFrame({
        "column": data.columns,
        "total_records": len(data),

        "missing_values": [
            int(data[column].isna().sum())
            for column in data.columns
        ],

        "missing_percentage": [
            round(
                data[column].isna().mean() * 100,
                2
            )
            for column in data.columns
        ],

        "unique_values": [
            int(data[column].nunique(dropna=True))
            for column in data.columns
        ]
    })

    output_file = (
        PROCESSED_DIR / "data_quality_report.csv"
    )

    report.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nQuality report saved: {output_file}"
    )

    return report


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(data):

    # Save cleaned annotations
    cleaned_file = (
        PROCESSED_DIR / "leaf_annotations_clean.csv"
    )

    data.to_csv(
        cleaned_file,
        index=False
    )

    # Save high-confidence annotations
    high_confidence = data[
        data["confidence"] == 1
    ].copy()

    high_confidence_file = (
        PROCESSED_DIR / "high_confidence_annotations.csv"
    )

    high_confidence.to_csv(
        high_confidence_file,
        index=False
    )

    # Generate column-wise quality report
    generate_quality_report(data)

    # Generate disease summary
    disease_summary = (
        data["disease_label"]
        .value_counts(dropna=False)
        .rename_axis("disease_label")
        .reset_index(name="record_count")
    )

    summary_file = (
        PROCESSED_DIR / "annotation_summary.csv"
    )

    disease_summary.to_csv(
        summary_file,
        index=False
    )

    # Generate advanced quality metrics
    quality_metrics = analyze_annotation_quality(data)

    metrics_file = (
        PROCESSED_DIR / "annotation_quality_metrics.csv"
    )

    pd.DataFrame(
        [quality_metrics]
    ).to_csv(
        metrics_file,
        index=False
    )

    print("\nPROCESSED FILES SAVED")
    print("-" * 45)

    print(cleaned_file)
    print(high_confidence_file)
    print(summary_file)
    print(metrics_file)

    print("\nADVANCED QUALITY METRICS")
    print("-" * 45)

    for key, value in quality_metrics.items():
        print(f"{key}: {value}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 55)
    print("TERRASPECTRA ANNOTATION PREPROCESSING")
    print("=" * 55)

    data = load_annotations()

    cleaned_data = clean_annotations(data)

    save_processed_data(cleaned_data)

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()