import pandas as pd
from pathlib import Path

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

INPUT_FILE = RAW_DIR / "Data_description.csv"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLUMNS = [
    "pot",
    "side",
    "leaf",
    "genotype",
    "treatment",
    "confidence"
]

# Recognized disease labels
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
# LOAD RAW ANNOTATIONS
# ============================================================

def load_annotations():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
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
        raise ValueError("The annotation dataset is empty.")

    if len(data.columns) != len(REQUIRED_COLUMNS):
        raise ValueError(
            "Unexpected dataset structure. "
            "Expected exactly 6 annotation columns."
        )

    data.columns = REQUIRED_COLUMNS

    print("Raw dataset loaded successfully.")
    print("Raw records:", len(data))

    return data


# ============================================================
# CLEAN ANNOTATIONS
# ============================================================

def clean_annotations(data):

    data = data.copy()

    # Normalize text columns
    text_columns = ["side", "genotype", "treatment"]

    for column in text_columns:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
        )

    # Convert numeric columns safely
    numeric_columns = ["pot", "leaf", "confidence"]

    for column in numeric_columns:

        original_values = data[column].copy()

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        invalid_count = (
            original_values.notna() &
            data[column].isna()
        ).sum()

        if invalid_count:
            print(
                f"Warning: {invalid_count} invalid values "
                f"found in {column}."
            )

    # Normalize treatment labels
    normalized_treatment = (
        data["treatment"]
        .str.lower()
        .str.replace("_", "-", regex=False)
        .str.strip()
    )

    # Map recognized labels only
    data["disease_label"] = (
        normalized_treatment.map(DISEASE_MAPPING)
        .astype("Int64")
    )

    # Duplicate detection
    duplicate_count = data.duplicated(
        subset=["pot", "side", "leaf"]
    ).sum()

    print("\nData validation results")
    print("-----------------------")
    print("Total records:", len(data))
    print("Duplicate records:", duplicate_count)
    print("Missing values:", data.isna().sum().sum())

    unknown_labels = (
        data.loc[
            data["disease_label"].isna(),
            "treatment"
        ]
        .value_counts(dropna=False)
    )

    print(
        "Unrecognized treatment labels:",
        len(data[data["disease_label"].isna()])
    )

    if not unknown_labels.empty:
        print("\nUnrecognized treatment values:")
        print(unknown_labels)

    return data


# ============================================================
# GENERATE DATA QUALITY REPORT
# ============================================================

def generate_quality_report(data):

    report = []

    for column in data.columns:

        report.append({
            "column": column,
            "total_records": len(data),
            "missing_values": int(data[column].isna().sum()),
            "missing_percentage": round(
                data[column].isna().mean() * 100, 2
            ),
            "unique_values": int(data[column].nunique())
        })

    quality_report = pd.DataFrame(report)

    quality_report.to_csv(
        PROCESSED_DIR / "data_quality_report.csv",
        index=False
    )

    return quality_report


# ============================================================
# SAVE PROCESSED DATA
# ============================================================

def save_processed_data(data):

    # Save all cleaned annotations
    data.to_csv(
        PROCESSED_DIR / "leaf_annotations_clean.csv",
        index=False
    )

    # Save high-confidence records
    high_confidence = data[
        data["confidence"] == 1
    ].copy()

    high_confidence.to_csv(
        PROCESSED_DIR / "high_confidence_annotations.csv",
        index=False
    )

    # Save data quality report
    quality_report = generate_quality_report(data)

    # Calculate disease statistics
    infected = int(
        (data["disease_label"] == 1).sum()
    )

    non_infected = int(
        (data["disease_label"] == 0).sum()
    )

    unknown = int(
        data["disease_label"].isna().sum()
    )

    print("\n================================")
    print("     PREPROCESSING SUMMARY")
    print("================================")

    print("Total annotations:", len(data))
    print("High-confidence records:", len(high_confidence))
    print("Infected:", infected)
    print("Non-infected:", non_infected)
    print("Unknown disease labels:", unknown)

    print("\nGenerated files:")
    print("- leaf_annotations_clean.csv")
    print("- high_confidence_annotations.csv")
    print("- data_quality_report.csv")

    print("\nData quality report:")
    print(quality_report.to_string(index=False))

    print("\nPreprocessing completed successfully!")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\nStarting TerraSpectra preprocessing...\n")

    data = load_annotations()

    data = clean_annotations(data)

    save_processed_data(data)


if __name__ == "__main__":
    main()