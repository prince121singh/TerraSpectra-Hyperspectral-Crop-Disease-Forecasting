import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "collection_analysis.csv"

FIGURE_DIR = ROOT / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(filename):

    path = FIGURE_DIR / filename

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", path)


def main():

    print("\nStarting TerraSpectra Visualization...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Run analyze_collection.py first."
        )

    df = pd.read_csv(DATA_PATH)

    # 1. VNIR vs SWIR collection trends
    for column in ["G_count", "D_count"]:

        plt.figure(figsize=(11, 6))

        for sensor in ["VNIR", "SWIR"]:

            subset = df[df["sensor"] == sensor]

            trend = subset.groupby("dpi")[column].sum()

            plt.plot(
                trend.index,
                trend.values,
                marker="o",
                label=sensor
            )

        plt.title(f"{column} Collection Trend")
        plt.xlabel("Days Post Inoculation (DPI)")
        plt.ylabel("Recorded Count")
        plt.legend()
        plt.grid(alpha=0.3)

        save_plot(f"{column}_sensor_comparison.png")

    # 2. Treatment-wise G count
    for treatment in ["Infected", "Non-infected"]:

        subset = df[df["treatment"] == treatment]

        trend = subset.groupby("dpi")["G_count"].sum()

        plt.figure(figsize=(11, 6))

        plt.plot(
            trend.index,
            trend.values,
            marker="o"
        )

        plt.title(f"G Count Trend - {treatment}")
        plt.xlabel("Days Post Inoculation (DPI)")
        plt.ylabel("Recorded G Count")
        plt.grid(alpha=0.3)

        save_plot(
            f"G_count_{treatment.lower().replace('-', '_')}.png"
        )

    # 3. Genotype comparison
    genotype_data = (
        df.groupby("genotype")[
            ["G_count", "D_count"]
        ].sum()
    )

    genotype_data.plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("Collection Count by Wheat Genotype")
    plt.xlabel("Genotype")
    plt.ylabel("Recorded Count")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)

    save_plot("genotype_comparison.png")

    # 4. Missing data status
    status_data = pd.concat([

        df.groupby(
            ["sensor", "G_status"]
        ).size().unstack(fill_value=0),

        df.groupby(
            ["sensor", "D_status"]
        ).size().unstack(fill_value=0)

    ], axis=0)

    status_data.plot(
        kind="bar",
        stacked=True,
        figsize=(11, 6)
    )

    plt.title("Missing Data Status by Sensor and Measurement")
    plt.xlabel("Sensor and Measurement")
    plt.ylabel("Number of Records")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)

    save_plot("missing_data_analysis.png")

    # 5. Treatment distribution
    treatment_data = (
        df.drop_duplicates(
            subset=["sensor", "pot", "treatment"]
        )
        .groupby(["sensor", "treatment"])
        .size()
        .unstack(fill_value=0)
    )

    treatment_data.plot(
        kind="bar",
        figsize=(9, 6)
    )

    plt.title("Treatment Distribution by Sensor")
    plt.xlabel("Sensor")
    plt.ylabel("Number of Pots")
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)

    save_plot("treatment_distribution.png")

    print("\nAll visualizations completed successfully!")


if __name__ == "__main__":
    main()