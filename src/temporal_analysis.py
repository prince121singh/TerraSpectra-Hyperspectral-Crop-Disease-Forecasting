from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "sensor",
    "pot",
    "dpi",
    "G_status",
    "D_status",
}


def validate_temporal_data(data):
    """Validate and prepare collection data."""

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

    for column in ["sensor", "G_status", "D_status"]:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    return df


def analyze_temporal_sampling(data):
    """Analyze temporal observation gaps for every sensor-pot pair."""

    df = validate_temporal_data(data)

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


def analyze_temporal_trends(data):
    """
    Analyze observation counts and rates across DPI
    for every sensor.
    """

    df = validate_temporal_data(data)

    records = []

    for (sensor, dpi), group in df.groupby(
        ["sensor", "dpi"], dropna=False
    ):

        total_records = len(group)

        g_observed = group["G_status"].eq("Observed").sum()
        d_observed = group["D_status"].eq("Observed").sum()

        records.append({
            "sensor": sensor,
            "dpi": dpi,
            "total_records": total_records,
            "G_observed_count": int(g_observed),
            "D_observed_count": int(d_observed),
            "G_observation_rate": round(
                g_observed / total_records * 100, 2
            ),
            "D_observation_rate": round(
                d_observed / total_records * 100, 2
            ),
        })

    result = pd.DataFrame(records)

    return result.sort_values(
        ["sensor", "dpi"]
    ).reset_index(drop=True)


def analyze_temporal_continuity(data):
    """
    Identify unobserved scheduled sampling points
    between consecutive observed DPI values.
    """

    df = validate_temporal_data(data)

    records = []

    for (sensor, pot), group in df.groupby(
        ["sensor", "pot"], dropna=False
    ):

        scheduled_days = sorted(
            group["dpi"].unique().tolist()
        )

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

            missed_points = []

            for left, right in zip(
                observed_days, observed_days[1:]
            ):

                missed = [
                    day for day in scheduled_days
                    if left < day < right
                ]

                missed_points.extend(missed)

            records.append({
                "sensor": sensor,
                "pot": pot,
                "measurement": label,
                "observed_days": len(observed_days),
                "missed_scheduled_points": len(
                    set(missed_points)
                ),
                "maximum_consecutive_gap": max(
                    [
                        right - left
                        for left, right in zip(
                            observed_days,
                            observed_days[1:]
                        )
                    ],
                    default=None
                ),
                "continuity_status": (
                    "Insufficient observations"
                    if len(observed_days) < 2
                    else (
                        "Continuous"
                        if not missed_points
                        else "Gaps detected"
                    )
                ),
            })

    return pd.DataFrame(records)


def analyze_temporal_coverage(data):
    """
    Calculate sensor-wise observation and sampling coverage.
    """

    df = validate_temporal_data(data)

    records = []

    for sensor, group in df.groupby("sensor"):

        total_records = len(group)

        g_observed = group["G_status"].eq("Observed").sum()
        d_observed = group["D_status"].eq("Observed").sum()

        records.append({
            "sensor": sensor,
            "total_records": total_records,
            "G_observed": int(g_observed),
            "G_not_sampled": int(
                group["G_status"].eq("Not sampled").sum()
            ),
            "G_technical_missing": int(
                group["G_status"].eq("Technical missing").sum()
            ),
            "G_coverage_percentage": round(
                g_observed / total_records * 100, 2
            ),
            "D_observed": int(d_observed),
            "D_not_sampled": int(
                group["D_status"].eq("Not sampled").sum()
            ),
            "D_technical_missing": int(
                group["D_status"].eq("Technical missing").sum()
            ),
            "D_coverage_percentage": round(
                d_observed / total_records * 100, 2
            ),
        })

    return pd.DataFrame(records)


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

    # Existing analysis
    detail, summary = analyze_temporal_sampling(data)

    # New temporal analyses
    trends = analyze_temporal_trends(data)

    continuity = analyze_temporal_continuity(data)

    coverage = analyze_temporal_coverage(data)

    # Save reports
    reports = {
        "temporal_sampling_detail.csv": detail,
        "temporal_sampling_summary.csv": summary,
        "temporal_trend_analysis.csv": trends,
        "temporal_continuity_report.csv": continuity,
        "temporal_coverage_summary.csv": coverage,
    }

    for filename, report in reports.items():
        report.to_csv(
            output_dir / filename,
            index=False
        )

    print("\nADVANCED TEMPORAL ANALYSIS")
    print("=" * 55)

    print("\nSENSOR-WISE TEMPORAL SUMMARY")
    print(summary.to_string(index=False))

    print("\nTEMPORAL TREND ANALYSIS")
    print(trends.head(10).to_string(index=False))

    print("\nTEMPORAL CONTINUITY")
    print(
        continuity["continuity_status"]
        .value_counts()
        .to_string()
    )

    print("\nTEMPORAL COVERAGE")
    print(coverage.to_string(index=False))

    print("\nTotal sensor-pot records:", len(detail))
    print("Reports generated:", len(reports))
    print("All temporal reports saved successfully.")


if __name__ == "__main__":
    main()