import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "leaf_annotations_clean.csv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data():
    """Load cleaned annotation data."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Please run preprocessing.py first."
        )

    data = pd.read_csv(DATA_PATH)
    return data


def basic_analysis(data):

    print("\n========== DATASET OVERVIEW ==========")

    print("Dataset shape:", data.shape)
    print("\nColumns:")
    print(data.columns.tolist())

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nTreatment distribution:")
    print(data["treatment"].value_counts())

    print("\nGenotype distribution:")
    print(data["genotype"].value_counts())

    print("\nConfidence distribution:")
    print(data["confidence"].value_counts())

    print("\nGenotype vs Treatment:")
    print(pd.crosstab(data["genotype"], data["treatment"]))


def plot_treatment_distribution(data):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=data,
        x="treatment",
        hue="treatment",
        palette="Set2",
        legend=False
    )

    plt.title("Infected vs Non-infected Leaves")
    plt.xlabel("Treatment")
    plt.ylabel("Number of Leaves")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "treatment_distribution.png",
        dpi=300
    )

    plt.close()


def plot_genotype_distribution(data):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=data,
        x="genotype",
        hue="genotype",
        palette="Set1",
        legend=False
    )

    plt.title("Leaf Distribution by Genotype")
    plt.xlabel("Genotype")
    plt.ylabel("Number of Leaves")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "genotype_distribution.png",
        dpi=300
    )

    plt.close()


def plot_confidence_distribution(data):

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=data,
        x="confidence",
        hue="confidence",
        palette="viridis",
        legend=False
    )

    plt.title("Annotation Confidence Distribution")
    plt.xlabel("Confidence Level")
    plt.ylabel("Number of Leaves")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "confidence_distribution.png",
        dpi=300
    )

    plt.close()


def plot_genotype_treatment(data):

    cross_data = pd.crosstab(
        data["genotype"],
        data["treatment"]
    )

    cross_data.plot(
        kind="bar",
        figsize=(9, 5),
        colormap="Set2"
    )

    plt.title("Treatment Distribution Across Genotypes")
    plt.xlabel("Genotype")
    plt.ylabel("Number of Leaves")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "genotype_vs_treatment.png",
        dpi=300
    )

    plt.close()


def save_summary(data):

    summary = {
        "total_annotations": len(data),
        "infected_leaves": int(
            (data["disease_label"] == 1).sum()
        ),
        "non_infected_leaves": int(
            (data["disease_label"] == 0).sum()
        ),
        "high_confidence_records": int(
            (data["confidence"] == 1).sum()
        ),
        "genotypes": int(data["genotype"].nunique())
    }

    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["Metric", "Value"]
    )

    summary_df.to_csv(
        REPORT_DIR / "eda_summary.csv",
        index=False
    )

    print("\nEDA summary saved successfully!")


def main():

    print("Starting TerraSpectra EDA...")

    data = load_data()

    basic_analysis(data)

    plot_treatment_distribution(data)
    plot_genotype_distribution(data)
    plot_confidence_distribution(data)
    plot_genotype_treatment(data)

    save_summary(data)

    print("\nEDA completed successfully!")
    print("Graphs saved inside reports/figures/")


if __name__ == "__main__":
    main()