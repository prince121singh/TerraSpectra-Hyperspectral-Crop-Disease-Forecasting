from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "collection_analysis.csv"

FEATURE_PATH = ROOT / "data" / "processed" / "collection_features.csv"

FIGURE_DIR = ROOT / "reports" / "figures"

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


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_collection_data(file_path=DATA_PATH):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError("Collection dataset is empty.")

    missing = REQUIRED_COLUMNS.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    data = data.copy()

    data["sensor"] = (
        data["sensor"].astype(str).str.strip().str.upper()
    )

    data["treatment"] = (
        data["treatment"].astype(str).str.strip().str.lower()
    )

    for column in ["G_count", "D_count", "dpi"]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


# ============================================================
# PLOT SAVING
# ============================================================

def save_plot(filename, figure=None, figure_dir=FIGURE_DIR):

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if figure is None:
        figure = plt.gcf()

    output_path = figure_dir / filename

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("Saved:", output_path)

    return output_path


# ============================================================
# SENSOR-WISE TREND ANALYSIS
# ============================================================

def plot_sensor_trends(data, figure_dir):

    generated = []

    for column in ["G_count", "D_count"]:

        fig, ax = plt.subplots(figsize=(11, 6))

        for sensor in sorted(data["sensor"].dropna().unique()):

            subset = data[data["sensor"] == sensor]

            trend = (
                subset.groupby("dpi")[column]
                .sum(min_count=1)
                .dropna()
            )

            if not trend.empty:

                ax.plot(
                    trend.index,
                    trend.values,
                    marker="o",
                    linewidth=2,
                    label=sensor
                )

        ax.set_title(
            f"{column} Collection Trend by Sensor"
        )

        ax.set_xlabel("Days Post Inoculation (DPI)")
        ax.set_ylabel("Total Recorded Count")

        ax.legend()
        ax.grid(alpha=0.3)

        generated.append(
            save_plot(
                f"{column}_advanced_sensor_trend.png",
                fig,
                figure_dir
            )
        )

    return generated


# ============================================================
# TREATMENT-WISE ANALYSIS
# ============================================================

def plot_treatment_trends(data, figure_dir):

    generated = []

    for treatment in sorted(
        data["treatment"].dropna().unique()
    ):

        subset = data[
            data["treatment"] == treatment
        ]

        trend = (
            subset.groupby("dpi")["G_count"]
            .sum(min_count=1)
            .dropna()
        )

        if trend.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.plot(
            trend.index,
            trend.values,
            marker="o",
            linewidth=2
        )

        ax.set_title(
            f"G Measurement Trend - {treatment.title()}"
        )

        ax.set_xlabel("Days Post Inoculation (DPI)")
        ax.set_ylabel("Total Recorded G Count")
        ax.grid(alpha=0.3)

        filename = (
            f"treatment_trend_"
            f"{treatment.replace(' ', '_').replace('-', '_')}.png"
        )

        generated.append(
            save_plot(filename, fig, figure_dir)
        )

    return generated


# ============================================================
# GENOTYPE COMPARISON
# ============================================================

def plot_genotype_comparison(data, figure_dir):

    summary = (
        data.groupby("genotype")[
            ["G_count", "D_count"]
        ].sum(min_count=1)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    summary.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Collection Count by Wheat Genotype")
    ax.set_xlabel("Genotype")
    ax.set_ylabel("Total Recorded Count")

    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    return save_plot(
        "advanced_genotype_comparison.png",
        fig,
        figure_dir
    )


# ============================================================
# MISSING DATA ANALYSIS
# ============================================================

def plot_missing_data(data, figure_dir):

    records = []

    for sensor in sorted(data["sensor"].dropna().unique()):

        subset = data[data["sensor"] == sensor]

        for column, label in [
            ("G_status", "G"),
            ("D_status", "D")
        ]:

            counts = subset[column].value_counts()

            for status, count in counts.items():

                records.append({
                    "group": f"{sensor}-{label}",
                    "status": status,
                    "count": count
                })

    summary = pd.DataFrame(records)

    pivot = summary.pivot(
        index="group",
        columns="status",
        values="count"
    ).fillna(0)

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax
    )

    ax.set_title("Measurement Status by Sensor")
    ax.set_xlabel("Sensor and Measurement")
    ax.set_ylabel("Number of Records")

    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    return save_plot(
        "advanced_missing_data_analysis.png",
        fig,
        figure_dir
    )


# ============================================================
# TREATMENT DISTRIBUTION
# ============================================================

def plot_treatment_distribution(data, figure_dir):

    unique_pots = data.drop_duplicates(
        subset=["sensor", "pot", "treatment"]
    )

    summary = (
        unique_pots.groupby(
            ["sensor", "treatment"]
        ).size()
        .unstack(fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    summary.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Treatment Distribution by Sensor")
    ax.set_xlabel("Sensor")
    ax.set_ylabel("Number of Pots")

    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

    return save_plot(
        "advanced_treatment_distribution.png",
        fig,
        figure_dir
    )


# ============================================================
# DPI SAMPLING HEATMAP
# ============================================================

def plot_sampling_heatmap(data, figure_dir):

    summary = (
        data.groupby(["sensor", "dpi"])
        .agg(
            G_observed=("G_status", lambda x: x.eq("Observed").sum()),
            D_observed=("D_status", lambda x: x.eq("Observed").sum()),
            total_records=("pot", "size")
        )
    )

    summary["coverage"] = (
        (
            summary["G_observed"] +
            summary["D_observed"]
        )
        / (summary["total_records"] * 2)
    ) * 100

    heatmap_data = summary["coverage"].unstack(
        level="sensor"
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    image = ax.imshow(
        heatmap_data.T,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_yticks(range(len(heatmap_data.columns)))
    ax.set_yticklabels(heatmap_data.columns)

    ax.set_xticks(range(len(heatmap_data.index)))
    ax.set_xticklabels(
        heatmap_data.index,
        rotation=45
    )

    ax.set_title("Sampling Coverage Across DPI and Sensors")
    ax.set_xlabel("Days Post Inoculation (DPI)")
    ax.set_ylabel("Sensor")

    fig.colorbar(
        image,
        ax=ax,
        label="Observed Measurement Coverage (%)"
    )

    return save_plot(
        "dpi_sampling_heatmap.png",
        fig,
        figure_dir
    )


# ============================================================
# MEASUREMENT DISTRIBUTION
# ============================================================

def plot_measurement_distribution(data, figure_dir):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    for ax, column, title in [
        (axes[0], "G_count", "G Count Distribution"),
        (axes[1], "D_count", "D Count Distribution")
    ]:

        values = data[column].dropna()

        if not values.empty:

            ax.hist(
                values,
                bins=15,
                edgecolor="black"
            )

        ax.set_title(title)
        ax.set_xlabel("Recorded Count")
        ax.set_ylabel("Frequency")
        ax.grid(alpha=0.3)

    return save_plot(
        "measurement_distribution.png",
        fig,
        figure_dir
    )


# ============================================================
# FEATURE ENGINEERING VISUALIZATION
# ============================================================

def plot_feature_coverage(feature_data, figure_dir):

    required = {
        "sensor",
        "sampling_coverage_percentage"
    }

    missing = required.difference(feature_data.columns)

    if missing:
        raise ValueError(
            f"Feature dataset missing columns: {sorted(missing)}"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    feature_data.boxplot(
        column="sampling_coverage_percentage",
        by="sensor",
        ax=ax
    )

    ax.set_title("Sampling Coverage Distribution by Sensor")
    ax.set_xlabel("Sensor")
    ax.set_ylabel("Sampling Coverage (%)")

    fig.suptitle("")

    return save_plot(
        "feature_sampling_coverage.png",
        fig,
        figure_dir
    )


def plot_feature_relationship(feature_data, figure_dir):

    required = {"G_mean", "D_mean", "sensor"}

    missing = required.difference(feature_data.columns)

    if missing:
        raise ValueError(
            f"Feature dataset missing columns: {sorted(missing)}"
        )

    fig, ax = plt.subplots(figsize=(9, 6))

    for sensor in sorted(
        feature_data["sensor"].dropna().unique()
    ):

        subset = feature_data[
            feature_data["sensor"] == sensor
        ]

        ax.scatter(
            subset["G_mean"],
            subset["D_mean"],
            label=sensor,
            alpha=0.7
        )

    ax.set_title("G Mean vs D Mean by Sensor")
    ax.set_xlabel("Mean G Count")
    ax.set_ylabel("Mean D Count")

    ax.legend()
    ax.grid(alpha=0.3)

    return save_plot(
        "feature_G_D_relationship.png",
        fig,
        figure_dir
    )


# ============================================================
# COMPLETE VISUALIZATION PIPELINE
# ============================================================

def generate_visualizations(
    data,
    figure_dir=FIGURE_DIR,
    feature_data=None
):

    if data.empty:
        raise ValueError(
            "Cannot generate visualizations from empty data."
        )

    missing = REQUIRED_COLUMNS.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    figure_dir = Path(figure_dir)

    generated = []

    generated.extend(
        plot_sensor_trends(data, figure_dir)
    )

    generated.extend(
        plot_treatment_trends(data, figure_dir)
    )

    generated.append(
        plot_genotype_comparison(data, figure_dir)
    )

    generated.append(
        plot_missing_data(data, figure_dir)
    )

    generated.append(
        plot_treatment_distribution(data, figure_dir)
    )

    generated.append(
        plot_sampling_heatmap(data, figure_dir)
    )

    generated.append(
        plot_measurement_distribution(data, figure_dir)
    )

    if feature_data is not None and not feature_data.empty:

        generated.append(
            plot_feature_coverage(
                feature_data,
                figure_dir
            )
        )

        generated.append(
            plot_feature_relationship(
                feature_data,
                figure_dir
            )
        )

    return generated


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nTERRASPECTRA ADVANCED VISUALIZATION")
    print("=" * 55)

    data = load_collection_data()

    print("Collection records:", len(data))

    feature_data = None

    if FEATURE_PATH.exists():

        feature_data = pd.read_csv(FEATURE_PATH)

        print(
            "Feature records:",
            len(feature_data)
        )

    generated = generate_visualizations(
        data,
        FIGURE_DIR,
        feature_data
    )

    print("\nVISUALIZATION SUMMARY")
    print("=" * 55)

    print("Generated charts:", len(generated))

    print("\nAll visualizations completed successfully!")


if __name__ == "__main__":
    main()