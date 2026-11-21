import pandas as pd
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_annotations():

    file_path = RAW_DIR / "Data_description.csv"

    data = pd.read_csv(
        file_path,
        sep=";",
        skiprows=2,
        encoding="cp1252",
        engine="python",
        usecols=range(6)
    )

    return data


def clean_annotations(data):

    data.columns = [
        "pot",
        "side",
        "leaf",
        "genotype",
        "treatment",
        "confidence"
    ]

    # Remove unnecessary whitespace
    for column in ["side", "genotype", "treatment"]:
        data[column] = data[column].astype(str).str.strip()

    # Convert numeric columns
    data["pot"] = pd.to_numeric(data["pot"])
    data["leaf"] = pd.to_numeric(data["leaf"])
    data["confidence"] = pd.to_numeric(data["confidence"])

    # Binary target
    data["disease_label"] = (
        data["treatment"].str.lower() == "infected"
    ).astype(int)

    # Duplicate check
    duplicates = data.duplicated(
        subset=["pot", "side", "leaf"]
    ).sum()

    print("Duplicate records:", duplicates)

    return data


def save_processed_data(data):

    # Save complete annotations
    data.to_csv(
        PROCESSED_DIR / "leaf_annotations_clean.csv",
        index=False
    )

    # Save high-confidence annotations separately
    high_confidence = data[
        data["confidence"] == 1
    ].copy()

    high_confidence.to_csv(
        PROCESSED_DIR / "high_confidence_annotations.csv",
        index=False
    )

    print("\nProcessing completed!")
    print("Total annotations:", len(data))
    print("High-confidence annotations:", len(high_confidence))
    print("Infected:", (data["disease_label"] == 1).sum())
    print("Non-infected:", (data["disease_label"] == 0).sum())

    print("\nSaved files:")
    print("leaf_annotations_clean.csv")
    print("high_confidence_annotations.csv")


def main():

    data = load_annotations()

    data = clean_annotations(data)

    save_processed_data(data)


if __name__ == "__main__":
    main()
