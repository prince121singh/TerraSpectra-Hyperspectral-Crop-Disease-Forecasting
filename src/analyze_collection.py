import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DATES = [
    -1, 0, 4, 5, 6, 7, 8, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20
]


def process_collection_file(filename, sensor):

    path = RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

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

    data = data[
        data.iloc[:, 0].str.strip().str.match(
            r"^\d+$", na=False
        )
    ].copy()

    data = data[
        data.iloc[:, 2].str.strip().isin(
            ["Infected", "Non-infected"]
        )
    ].copy()

    records = []

    for _, row in data.iterrows():

        for i, date in enumerate(DATES):

            g = str(row.iloc[3 + i * 2]).strip()
            d = str(row.iloc[4 + i * 2]).strip()

            records.append({

                "sensor": sensor,
                "pot": row.iloc[0].strip(),
                "genotype": row.iloc[1].strip(),
                "treatment": row.iloc[2].strip(),
                "dpi": date,

                "G_count": g,
                "D_count": d,

                "G_status": (
                    "Not sampled" if g == ""
                    else "Technical missing" if g.upper() == "NA"
                    else "Observed"
                ),

                "D_status": (
                    "Not sampled" if d == ""
                    else "Technical missing" if d.upper() == "NA"
                    else "Observed"
                )

            })

    result = pd.DataFrame(records)

    for col in ["G_count", "D_count"]:

        result[col] = pd.to_numeric(
            result[col].replace("", pd.NA).replace("NA", pd.NA),
            errors="coerce"
        )

    return result


def main():

    print("Starting TerraSpectra analysis...")

    vnir = process_collection_file(
        "VNIR_data.csv", "VNIR"
    )

    swir = process_collection_file(
        "SWIR_data.csv", "SWIR"
    )

    combined = pd.concat(
        [vnir, swir],
        ignore_index=True
    )

    output = PROCESSED_DIR / "collection_analysis.csv"

    combined.to_csv(output, index=False)

    print("\nTotal records:", len(combined))

    print("\nSensor distribution:")
    print(combined["sensor"].value_counts())

    print("\nTreatment distribution:")
    print(combined["treatment"].value_counts())

    print("\nG status:")
    print(combined["G_status"].value_counts())

    print("\nD status:")
    print(combined["D_status"].value_counts())

    print("\nDuplicate records:", combined.duplicated().sum())

    print("\nSaved:", output)


if __name__ == "__main__":
    main()