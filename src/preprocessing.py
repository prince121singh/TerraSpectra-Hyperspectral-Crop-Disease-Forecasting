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

NUMERIC_COLUMNS = [
    "pot",
    "leaf",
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
        raise ValueError(
            "Annotation dataset is empty."
        )

    if len(data.columns) != 6:
        raise ValueError(
            "Unexpected annotation dataset structure."
        )

    data.columns = REQUIRED_COLUMNS

    return data


# ============================================================
# SCHEMA VALIDATION
# ============================================================

def validate_schema(data):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "Annotation dataset is empty."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return True


# ============================================================
# CLEAN ANNOTATIONS
# ============================================================

def clean_annotations(data):

    validate_schema(data)

    data = data.copy()

    # Normalize text columns
    for column in [
        "side",
        "genotype",
        "treatment"
    ]:

        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
        )

    # Convert numeric columns
    for column in NUMERIC_COLUMNS:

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

    validate_schema(data)

    data = data.copy()

    total_records = len(data)

    required_quality_columns = [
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

    # Numeric validation
    invalid_numeric_count = 0

    for column in ["pot", "leaf"]:

        numeric_values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_numeric_count += int(
            numeric_values.isna().sum()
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

    # Missing required fields
    missing_required_fields = int(
        data[REQUIRED_COLUMNS]
        .isna()
        .any(axis=1)
        .sum()
    )

    # Identify records with validation problems
    invalid_rows = (
        data[REQUIRED_COLUMNS]
        .isna()
        .any(axis=1)
    )

    invalid_rows |= ~confidence.isin([1, 2])

    invalid_rows |= data["disease_label"].isna()

    for column in ["pot", "leaf"]:

        numeric_values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_rows |= numeric_values.isna()

    duplicate_mask = data.duplicated(
        subset=["pot", "side", "leaf"],
        keep="first"
    )

    invalid_rows |= duplicate_mask

    invalid_record_count = int(
        invalid_rows.sum()
    )

    # Project-defined quality indicator
    quality_score = round(
        max(
            0,
            100 - (
                invalid_record_count
                / total_records
                * 100
            )
        ),
        2
    )

    report = {

        "total_records": total_records,

        "duplicate_annotations": duplicate_count,

        "invalid_confidence_values": (
            invalid_confidence_count
        ),

        "missing_confidence_values": (
            missing_confidence_count
        ),

        "unknown_disease_labels": unknown_labels,

        "invalid_numeric_values": (
            invalid_numeric_count
        ),

        "missing_required_fields": (
            missing_required_fields
        ),

        "total_missing_values": total_missing,

        "missing_percentage": missing_percentage,

        "invalid_records": invalid_record_count,

        "valid_records": (
            total_records - invalid_record_count
        ),

        "validation_status": (
            "PASS"
            if invalid_record_count == 0
            else "REVIEW REQUIRED"
        ),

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
# GENERATE VALIDATION REPORT
# ============================================================

def generate_validation_report(data):

    metrics = analyze_annotation_quality(data)

    checks = {

        "Schema validation": (
            "PASS"
        ),

        "Duplicate annotations": (
            "PASS"
            if metrics["duplicate_annotations"] == 0
            else "REVIEW"
        ),

        "Confidence validation": (
            "PASS"
            if (
                metrics["invalid_confidence_values"] == 0
                and metrics["missing_confidence_values"] == 0
            )
            else "REVIEW"
        ),

        "Disease label validation": (
            "PASS"
            if metrics["unknown_disease_labels"] == 0
            else "REVIEW"
        ),

        "Numeric validation": (
            "PASS"
            if metrics["invalid_numeric_values"] == 0
            else "REVIEW"
        ),

        "Required field validation": (
            "PASS"
            if metrics["missing_required_fields"] == 0
            else "REVIEW"
        )
    }

    report = pd.DataFrame([

        {
            "validation_check": name,
            "status": status
        }

        for name, status in checks.items()

    ])

    output_file = (
        PROCESSED_DIR
        / "annotation_validation_report.csv"
    )

    report.to_csv(
        output_file,
        index=False
    )

    print(
        f"\nValidation report saved: {output_file}"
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
        PROCESSED_DIR
        / "high_confidence_annotations.csv"
    )

    high_confidence.to_csv(
        high_confidence_file,
        index=False
    )

    # Generate column-wise quality report
    generate_quality_report(data)

    # Generate validation report
    generate_validation_report(data)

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
        PROCESSED_DIR
        / "annotation_quality_metrics.csv"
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

    print(
        "TERRASPECTRA ADVANCED ANNOTATION VALIDATION"
    )

    print("=" * 55)

    data = load_annotations()

    cleaned_data = clean_annotations(data)

    save_processed_data(cleaned_data)

    print(
        "\nPreprocessing completed successfully."
    )


if __name__ == "__main__":

    main()