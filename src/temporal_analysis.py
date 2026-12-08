from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "sensor",
    "pot",
    "dpi",
    "G_status",
    "D_status",
}


def analyze_temporal_sampling(data):
    """Analyze temporal observation gaps for every sensor-pot pair."""

    missing = REQUIRED_COLUMNS.difference(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if data.empty:
        raise ValueError("Collection dataset is empty.")

    df = data.copy()

    df["dpi"] = pd.to_numeric(
        df["dpi"], errors="coerce"
    )

    df = df.dropna(subset=["dpi"])

    if df.empty:
        raise ValueError("No valid numeric DPI values found.")

    for column in ["G_status", "D_status"]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    records = []

    for (sensor, pot), group in df.groupby(
        ["sensor", "pot"], dropna=False
    ):

        scheduled_days = sorted(
            group["dpi"].unique().tolist()
        )

        scheduled_gaps = [
            right - left
            for left, right in zip(
                scheduled_days, scheduled_days[1:]
            )
        ]

        record = {
            "sensor": sensor,
            "pot": pot,
            "scheduled_sampling_days": len(scheduled_days),
            "first_scheduled_dpi": scheduled_days[0],
            "last_scheduled_dpi": scheduled_days[-1],
            "largest_scheduled_interval": (
                max(scheduled_gaps) if scheduled_gaps else 0
            ),
        }

        for label, status_column in [
            ("G", "G_status"),
            ("D", "D_status"),
        ]:

            observed_days = sorted(
                group.loc[
                    group[status_column].eq("Observed"),
                    "dpi"
                ].unique().tolist()
            )

            gaps = [
                right - left
                for left, right in zip(
                    observed_days, observed_days[1:]
                )
            ]

            observed_count = len(observed_days)
            scheduled_count = len(scheduled_days)

            record.update({
                f"{label}_observed_days": observed_count,

                f"{label}_observation_rate": round(
                    observed_count / scheduled_count * 100,
                    2
                ) if scheduled_count else 0,

                f"{label}_first_observed_dpi": (
                    observed_days[0] if observed_days else None
                ),

                f"{label}_last_observed_dpi": (
                    observed_days[-1] if observed_days else None
                ),

                f"{label}_average_observation_gap": round(
                    sum(gaps) / len(gaps), 2
                ) if gaps else None,

                f"{label}_maximum_observation_gap": (
                    max(gaps) if gaps else None
                ),

                f"{label}_observation_gap_count": len(gaps),
            })

        records.append(record)

    detail = pd.DataFrame(records)

    summary = (
        detail.groupby("sensor")
        .agg(
            total_pots=("pot", "nunique"),
            average_G_observation_rate=(
                "G_observation_rate", "mean"
            ),
            average_D_observation_rate=(
                "D_observation_rate", "mean"
            ),
            average_G_maximum_gap=(
                "G_maximum_observation_gap", "mean"
            ),
            average_D_maximum_gap=(
                "D_maximum_observation_gap", "mean"
            ),
        )
        .reset_index()
    )

    percentage_columns = [
        "average_G_observation_rate",
        "average_D_observation_rate",
    ]

    summary[percentage_columns] = (
        summary[percentage_columns].round(2)
    )

    gap_columns = [
        "average_G_maximum_gap",
        "average_D_maximum_gap",
    ]

    summary[gap_columns] = summary[gap_columns].round(2)

    return detail, summary


def main():
    project_root = Path(__file__).resolve().parent.parent

    input_file = (
        project_root
        / "data"
        / "processed"
        / "collection_analysis.csv"
    )

    output_dir = project_root / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_file)

    detail, summary = analyze_temporal_sampling(data)

    detail.to_csv(
        output_dir / "temporal_sampling_detail.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "temporal_sampling_summary.csv",
        index=False
    )

    print("TEMPORAL SAMPLING ANALYSIS")
    print("=" * 45)
    print(summary.to_string(index=False))
    print("\nDetailed records:", len(detail))
    print("Reports saved successfully.")


if __name__ == "__main__":
    main()
