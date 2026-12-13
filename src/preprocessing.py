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

NUMERIC_COLUMNS = ["pot", "leaf", "confidence"]

VALID_CATEGORIES = {
    "side": {"D", "G"},
    "genotype": {"EPO_67", "EPO_68"},
    "treatment": {"Infected", "Non-infected"}
}

NUMERIC_RANGES = {
    "pot": (1, 48),
    "leaf": (1, 3),
    "confidence": (1, 2)
}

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
# TEXT NORMALIZATION
# ============================================================

def normalize_text_columns(data):

    data = data.copy()

    for column in ["side", "genotype", "treatment"]:

        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
        )

    # Standardize category capitalization
    data["side"] = data["side"].str.upper()

    data["genotype"] = data["genotype"].str.upper()

    treatment_normalized = (
        data["treatment"]
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.strip()
    )

    treatment_mapping = {
        "infected": "Infected",
        "non-infected": "Non-infected",
        "non infected": "Non-infected",
        "noninfected": "Non-infected"
    }

    data["treatment"] = treatment_normalized.map(
        treatment_mapping
    ).fillna(data["treatment"])

    return data


# ============================================================
# NUMERIC VALIDATION
# ============================================================

def validate_numeric_columns(data):

    data = data.copy()

    for column in NUMERIC_COLUMNS:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


# ============================================================
# CATEGORY VALIDATION
# ============================================================

def analyze_category_issues(data):

    issues = {}

    for column, allowed_values in VALID_CATEGORIES.items():

        invalid_mask = (
            data[column].notna()
            & ~data[column].isin(allowed_values)
        )

        issues[column] = int(invalid_mask.sum())

    return issues


# ============================================================
# NUMERIC RANGE VALIDATION
# ============================================================

def analyze_numeric_issues(data):

    issues = {}

    for column, (minimum, maximum) in NUMERIC_RANGES.items():

        values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_mask = (
            values.isna()
            | (values < minimum)
            | (values > maximum)
        )

        issues[column] = int(invalid_mask.sum())

    return issues


# ============================================================
# MISSING DATA ANALYSIS
# ============================================================

def analyze_missing_data(data):

    total_records = len(data)

    report = pd.DataFrame({

        "column": data.columns,

        "total_records": total_records,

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

    return report


# ============================================================
# CLEAN ANNOTATIONS
# ============================================================

def clean_annotations(data):

    validate_schema(data)

    data = normalize_text_columns(data)

    data = validate_numeric_columns(data)

    normalized_treatment = (
        data["treatment"]
        .astype("string")
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.strip()
    )

    data["disease_label"] = (
        normalized_treatment
        .map(DISEASE_MAPPING)
        .astype("Int64")
    )

    # --------------------------------------------------------
    # Row-level validation
    # --------------------------------------------------------

    quality_issues = []

    for index in data.index:

        row_issues = []

        # Missing fields
        for column in REQUIRED_COLUMNS:

            if pd.isna(data.at[index, column]):
                row_issues.append(
                    f"Missing {column}"
                )

        # Category validation
        for column, allowed_values in VALID_CATEGORIES.items():

            value = data.at[index, column]

            if pd.notna(value) and value not in allowed_values:

                row_issues.append(
                    f"Invalid {column}"
                )

        # Numeric validation
        for column, (minimum, maximum) in NUMERIC_RANGES.items():

            value = data.at[index, column]

            if pd.isna(value):

                continue

            if value < minimum or value > maximum:

                row_issues.append(
                    f"Out of range {column}"
                )

        # Unknown disease labels
        if pd.isna(data.at[index, "disease_label"]):

            row_issues.append(
                "Unknown treatment"
            )

        quality_issues.append(row_issues)

    data["quality_issues"] = [
        "; ".join(issues)
        for issues in quality_issues
    ]

    data["quality_status"] = [
        "REVIEW REQUIRED" if issues else "PASS"
        for issues in quality_issues
    ]

    # Duplicate detection
    duplicate_mask = data.duplicated(
        subset=["pot", "side", "leaf"],
        keep="first"
    )

    data["duplicate_annotation"] = duplicate_mask

    # Update quality status for duplicates
    data.loc[
        duplicate_mask,
        "quality_status"
    ] = "REVIEW REQUIRED"

    data.loc[
        duplicate_mask,
        "quality_issues"
    ] = (
        data.loc[duplicate_mask, "quality_issues"]
        .apply(
            lambda value:
            f"{value}; Duplicate annotation"
            if value
            else "Duplicate annotation"
        )
    )

    print("\nADVANCED PREPROCESSING SUMMARY")
    print("-" * 50)

    print(f"Total records: {len(data)}")

    print(
        "Missing values:",
        int(data[REQUIRED_COLUMNS].isna().sum().sum())
    )

    print(
        "Duplicate annotations:",
        int(duplicate_mask.sum())
    )

    print(
        "Records requiring review:",
        int((data["quality_status"] == "REVIEW REQUIRED").sum())
    )

    print("\nDisease distribution:")

    print(data["disease_label"].value_counts(dropna=False))

    return data


# ============================================================
# ADVANCED ANNOTATION QUALITY ANALYSIS
# ============================================================

def analyze_annotation_quality(data):

    validate_schema(data)

    if "disease_label" not in data.columns:

        raise ValueError(
            "Missing quality analysis columns: ['disease_label']"
        )

    total_records = len(data)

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

    invalid_confidence_count = int(
        (
            confidence.notna()
            & ~confidence.isin([1, 2])
        ).sum()
    )

    missing_confidence_count = int(
        confidence.isna().sum()
    )

    # Numeric validation
    invalid_numeric_count = 0

    for column in ["pot", "leaf"]:

        values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        minimum, maximum = NUMERIC_RANGES[column]

        invalid_numeric_count += int(
            (
                values.isna()
                | (values < minimum)
                | (values > maximum)
            ).sum()
        )

    # Category validation
    category_issues = analyze_category_issues(data)

    invalid_category_count = sum(
        category_issues.values()
    )

    # Unknown disease labels
    unknown_labels = int(
        data["disease_label"].isna().sum()
    )

    # Missing values
    total_missing = int(
        data.isna().sum().sum()
    )

    total_cells = total_records * len(data.columns)

    missing_percentage = round(
        total_missing / total_cells * 100,
        2
    ) if total_cells else 0

    missing_required_fields = int(
        data[REQUIRED_COLUMNS]
        .isna()
        .any(axis=1)
        .sum()
    )

    # Row-level invalid records
    invalid_rows = (
        data[REQUIRED_COLUMNS]
        .isna()
        .any(axis=1)
    )

    invalid_rows |= ~confidence.isin([1, 2])

    invalid_rows |= data["disease_label"].isna()

    for column, (minimum, maximum) in NUMERIC_RANGES.items():

        values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_rows |= (
            values.isna()
            | (values < minimum)
            | (values > maximum)
        )

    for column, allowed_values in VALID_CATEGORIES.items():

        invalid_rows |= (
            data[column].notna()
            & ~data[column].isin(allowed_values)
        )

    duplicate_mask = data.duplicated(
        subset=["pot", "side", "leaf"],
        keep="first"
    )

    invalid_rows |= duplicate_mask

    invalid_record_count = int(invalid_rows.sum())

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

        "invalid_confidence_values": invalid_confidence_count,

        "missing_confidence_values": missing_confidence_count,

        "unknown_disease_labels": unknown_labels,

        "invalid_numeric_values": invalid_numeric_count,

        "invalid_category_values": invalid_category_count,

        "invalid_side_values": category_issues["side"],

        "invalid_genotype_values": category_issues["genotype"],

        "invalid_treatment_values": category_issues["treatment"],

        "missing_required_fields": missing_required_fields,

        "total_missing_values": total_missing,

        "missing_percentage": missing_percentage,

        "invalid_records": invalid_record_count,

        "valid_records": total_records - invalid_record_count,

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

    report = analyze_missing_data(data)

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

        "Schema validation": "PASS",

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

        "Category validation": (
            "PASS"
            if metrics["invalid_category_values"] == 0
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

    cleaned_file = (
        PROCESSED_DIR / "leaf_annotations_clean.csv"
    )

    data.to_csv(
        cleaned_file,
        index=False
    )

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

    generate_quality_report(data)

    generate_validation_report(data)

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
        "TERRASPECTRA ADVANCED ANNOTATION PREPROCESSING"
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