from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "collection_analysis.csv"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

SENSORS = ["VNIR", "SWIR"]

REQUIRED_COLUMNS = [
    "sensor", "pot", "genotype", "treatment", "dpi",
    "G_count", "D_count", "G_status", "D_status"
]


def load_sensor_data(file_path=DATA_PATH):
    """Load and validate the processed sensor dataset."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Sensor dataset is empty.")

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not set(SENSORS).issubset(set(df["sensor"].dropna().unique())):
        raise ValueError("Both VNIR and SWIR sensor records are required.")

    for column in ["G_count", "D_count", "dpi"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def analyze_measurement_summary(df):
    """Compare observed measurement statistics between sensors."""

    records = []

    for sensor, group in df.groupby("sensor"):

        for column in ["G_count", "D_count"]:

            values = group[column]

            records.append({
                "sensor": sensor,
                "measurement": column,
                "total_records": len(group),
                "observed_count": int(values.count()),
                "missing_count": int(values.isna().sum()),
                "missing_percentage": round(
                    values.isna().mean() * 100, 2
                ),
                "mean": round(values.mean(), 4),
                "median": round(values.median(), 4),
                "std": round(values.std(), 4),
                "minimum": values.min(),
                "maximum": values.max()
            })

    return pd.DataFrame(records)


def analyze_status_distribution(df):
    """Compare observed, not sampled and technical missing statuses."""

    records = []

    for sensor, group in df.groupby("sensor"):

        for measurement in ["G", "D"]:

            status_column = f"{measurement}_status"

            counts = group[status_column].value_counts()

            for status, count in counts.items():

                records.append({
                    "sensor": sensor,
                    "measurement": measurement,
                    "status": status,
                    "record_count": int(count),
                    "percentage": round(
                        count / len(group) * 100, 2
                    )
                })

    return pd.DataFrame(records)


def analyze_group_comparison(df, group_column):
    """Compare measurements across genotype or treatment groups."""

    result = (
        df.groupby(
            ["sensor", group_column],
            dropna=False
        )
        .agg(
            total_records=("pot", "size"),
            G_observed_count=("G_count", "count"),
            G_mean=("G_count", "mean"),
            G_median=("G_count", "median"),
            D_observed_count=("D_count", "count"),
            D_mean=("D_count", "mean"),
            D_median=("D_count", "median")
        )
        .reset_index()
    )

    numeric_columns = [
        "G_mean", "G_median", "D_mean", "D_median"
    ]

    result[numeric_columns] = result[numeric_columns].round(4)

    return result


def analyze_dpi_comparison(df):
    """Compare sensor measurements across DPI."""

    result = (
        df.groupby(["sensor", "dpi"], dropna=False)
        .agg(
            total_records=("pot", "size"),
            G_observed_count=("G_count", "count"),
            G_mean=("G_count", "mean"),
            D_observed_count=("D_count", "count"),
            D_mean=("D_count", "mean")
        )
        .reset_index()
    )

    result[["G_mean", "D_mean"]] = (
        result[["G_mean", "D_mean"]].round(4)
    )

    return result


def analyze_sensor_comparison(df):
    """Generate all comparative analysis tables."""

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    missing = set(REQUIRED_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if not set(SENSORS).issubset(set(df["sensor"].dropna().unique())):
        raise ValueError("Both VNIR and SWIR sensor records are required.")

    return {
        "measurement_summary": analyze_measurement_summary(df),
        "status_distribution": analyze_status_distribution(df),
        "genotype_comparison": analyze_group_comparison(
            df, "genotype"
        ),
        "treatment_comparison": analyze_group_comparison(
            df, "treatment"
        ),
        "dpi_comparison": analyze_dpi_comparison(df)
    }


def save_comparison_charts(tables, figure_dir=FIGURE_DIR):
    """Save comparative visualizations."""

    import matplotlib.pyplot as plt

    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)

    summary = tables["measurement_summary"]

    for measurement in ["G_count", "D_count"]:

        subset = summary[
            summary["measurement"] == measurement
        ]

        plt.figure(figsize=(8, 5))

        plt.bar(
            subset["sensor"],
            subset["mean"]
        )

        plt.title(f"{measurement}: VNIR vs SWIR")
        plt.xlabel("Sensor")
        plt.ylabel("Mean observed count")
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            figure_dir / f"{measurement}_sensor_mean.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    status = tables["status_distribution"]

    for measurement in ["G", "D"]:

        subset = status[
            status["measurement"] == measurement
        ]

        pivot = subset.pivot(
            index="sensor",
            columns="status",
            values="record_count"
        ).fillna(0)

        pivot.plot(
            kind="bar",
            stacked=True,
            figsize=(9, 5)
        )

        plt.title(f"{measurement} Measurement Status by Sensor")
        plt.xlabel("Sensor")
        plt.ylabel("Number of records")
        plt.xticks(rotation=0)
        plt.tight_layout()

        plt.savefig(
            figure_dir / f"{measurement}_sensor_status.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()


def run_analysis(
    data_path=DATA_PATH,
    report_dir=REPORT_DIR,
    figure_dir=FIGURE_DIR
):
    """Run complete VNIR-SWIR comparative analysis."""

    print("\nTERRASPECTRA SENSOR COMPARATIVE ANALYSIS")
    print("=" * 55)

    df = load_sensor_data(data_path)

    print("Total records:", len(df))
    print("\nSensor distribution:")
    print(df["sensor"].value_counts())

    tables = analyze_sensor_comparison(df)

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    for name, table in tables.items():

        output = report_dir / f"sensor_{name}.csv"

        table.to_csv(output, index=False)

        print(f"\nSaved report: {output}")

    print("\nMEASUREMENT SUMMARY")
    print(tables["measurement_summary"].to_string(index=False))

    print("\nSTATUS DISTRIBUTION")
    print(tables["status_distribution"].to_string(index=False))

    save_comparison_charts(tables, figure_dir)

    print("\nAll sensor comparison reports and charts generated.")

    return tables


if __name__ == "__main__":
    run_analysis()
