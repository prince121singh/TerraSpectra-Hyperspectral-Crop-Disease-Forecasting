
import pandas as pd
from pathlib import Path

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DATES = [
    -1, 0, 4, 5, 6, 7, 8, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20
]

BASE_COLUMNS = ["pot", "genotype", "treatment"]
SENSORS = ["G", "D"]

VALID_TREATMENTS = {
    "infected",
    "non-infected"
}


# ============================================================
# LOAD AND VALIDATE RAW COLLECTION FILE
# ============================================================

def load_collection_file(filename):

    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Collection file not found: {path}"
        )

    data = pd.read_csv(
        path,
        sep=";",
        skiprows=4,
        header=None,
        encoding="cp1252",
        dtype=str,
        keep_default_na=False,
        engine="python"
    )

    expected_columns = len(BASE_COLUMNS) + (
        len(DATES) * len(SENSORS)
    )

    if data.shape[1] < expected_columns:
        raise ValueError(
            f"{filename}: Expected at least "
            f"{expected_columns} columns, "
            f"found {data.shape[1]}."
        )

    print(
        f"{filename} loaded: "
        f"{data.shape[0]} rows, "
        f"{data.shape[1]} columns"
    )

    return data


# ============================================================
# VALIDATE COLLECTION ROWS
# ============================================================

def validate_collection_rows(data, filename):

    data = data.copy()

    # Keep rows with numeric pot identifiers
    valid_pot = (
        data.iloc[:, 0]
        .str.strip()
        .str.fullmatch(r"\d+", na=False)
    )

    data = data.loc[valid_pot].copy()

    # Normalize treatment values for validation
    treatment = (
        data.iloc[:, 2]
        .str.strip()
        .str.lower()
    )

    valid_treatment = treatment.isin(
        VALID_TREATMENTS
    )

    rejected_rows = int((~valid_treatment).sum())

    if rejected_rows:
        print(
            f"Warning: {filename}: "
            f"{rejected_rows} rows excluded "
            "because of unrecognized treatment labels."
        )

    data = data.loc[valid_treatment].copy()

    if data.empty:
        raise ValueError(
            f"No valid collection records found in {filename}."
        )

    return data


# ============================================================
# MEASUREMENT STATUS CLASSIFICATION
# ============================================================

def classify_measurement(value):

    value = str(value).strip()

    if value == "":
        return "Not sampled"

    if value.upper() == "NA":
        return "Technical missing"

    return "Observed"


# ============================================================
# PROCESS INDIVIDUAL SENSOR FILE
# ============================================================

def process_collection_file(filename, sensor):

    if sensor not in ["VNIR", "SWIR"]:
        raise ValueError(
            f"Unsupported sensor: {sensor}"
        )

    data = load_collection_file(filename)

    data = validate_collection_rows(
        data,
        filename
    )

    records = []

    invalid_measurements = {
        "G_count": 0,
        "D_count": 0
    }

    for _, row in data.iterrows():

        for index, date in enumerate(DATES):

            g_raw = str(
                row.iloc[3 + index * 2]
            ).strip()

            d_raw = str(
                row.iloc[4 + index * 2]
            ).strip()

            g_value = (
                pd.NA
                if g_raw == "" or g_raw.upper() == "NA"
                else pd.to_numeric(g_raw, errors="coerce")
            )

            d_value = (
                pd.NA
                if d_raw == "" or d_raw.upper() == "NA"
                else pd.to_numeric(d_raw, errors="coerce")
            )

            if g_raw not in ("", "NA", "na", "Na"):
                if pd.isna(g_value):
                    invalid_measurements["G_count"] += 1

            if d_raw not in ("", "NA", "na", "Na"):
                if pd.isna(d_value):
                    invalid_measurements["D_count"] += 1

            records.append({

                "sensor": sensor,
                "pot": row.iloc[0].strip(),
                "genotype": row.iloc[1].strip(),
                "treatment": row.iloc[2].strip(),
                "dpi": date,

                "G_count": g_value,
                "D_count": d_value,

                "G_status": classify_measurement(g_raw),
                "D_status": classify_measurement(d_raw)

            })

    result = pd.DataFrame(records)

    # Reject unexpected non-numeric measurements
    total_invalid = sum(
        invalid_measurements.values()
    )

    if total_invalid:
        raise ValueError(
            f"{filename}: Found {total_invalid} "
            f"invalid measurement values. "
            f"Details: {invalid_measurements}"
        )

    print(f"\n{sensor} validation completed.")
    print("Source rows:", len(data))
    print("Generated records:", len(result))
    print("Invalid measurements:", total_invalid)

    return result


# ============================================================
# COLLECTION SUMMARY
# ============================================================

def generate_collection_summary(data):

    print("\n" + "=" * 45)
    print("       TERRASPECTRA COLLECTION SUMMARY")
    print("=" * 45)

    print("\nTotal records:", len(data))

    print("\nSensor distribution:")
    print(data["sensor"].value_counts())

    print("\nTreatment distribution:")
    print(data["treatment"].value_counts())

    print("\nGenotype distribution:")
    print(data["genotype"].value_counts())

    print("\nG measurement status:")
    print(data["G_status"].value_counts())

    print("\nD measurement status:")
    print(data["D_status"].value_counts())

    print(
        "\nMissing G measurements:",
        data["G_count"].isna().sum()
    )

    print(
        "Missing D measurements:",
        data["D_count"].isna().sum()
    )

    print(
        "\nDuplicate records:",
        data.duplicated().sum()
    )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    print("\nStarting TerraSpectra collection analysis...\n")

    vnir = process_collection_file(
        "VNIR_data.csv",
        "VNIR"
    )

    swir = process_collection_file(
        "SWIR_data.csv",
        "SWIR"
    )

    combined = pd.concat(
        [vnir, swir],
        ignore_index=True
    )

    # Validate final output schema
    expected_output_columns = [
        "sensor",
        "pot",
        "genotype",
        "treatment",
        "dpi",
        "G_count",
        "D_count",
        "G_status",
        "D_status"
    ]

    if list(combined.columns) != expected_output_columns:
        raise ValueError(
            "Unexpected final collection schema."
        )

    output = (
        PROCESSED_DIR /
        "collection_analysis.csv"
    )

    combined.to_csv(
        output,
        index=False
    )

    generate_collection_summary(combined)

    print("\nSaved successfully:", output)
    print("\nTerraSpectra analysis completed!")


if __name__ == "__main__":
    main()
