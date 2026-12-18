
import pandas as pd
import pytest

from src.temporal_analysis import (
    analyze_temporal_sampling,
    analyze_temporal_trends,
    analyze_temporal_continuity,
    analyze_temporal_coverage,
)


def sample_data():

    return pd.DataFrame({
        "sensor": ["VNIR"] * 4,
        "pot": [1, 1, 1, 1],
        "dpi": [-1, 0, 4, 5],

        "G_status": [
            "Observed",
            "Observed",
            "Not sampled",
            "Observed"
        ],

        "D_status": [
            "Observed",
            "Not sampled",
            "Observed",
            "Observed"
        ],
    })


# ==========================================
# EXISTING TEMPORAL SAMPLING TESTS
# ==========================================

def test_temporal_detail_record_count():

    detail, summary = analyze_temporal_sampling(
        sample_data()
    )

    assert len(detail) == 1
    assert len(summary) == 1


def test_G_observation_gap():

    detail, _ = analyze_temporal_sampling(
        sample_data()
    )

    row = detail.iloc[0]

    assert row["G_observed_days"] == 3
    assert row["G_maximum_observation_gap"] == 5


def test_D_observation_gap():

    detail, _ = analyze_temporal_sampling(
        sample_data()
    )

    row = detail.iloc[0]

    assert row["D_observed_days"] == 3
    assert row["D_maximum_observation_gap"] == 5


def test_observation_rate():

    detail, _ = analyze_temporal_sampling(
        sample_data()
    )

    row = detail.iloc[0]

    assert row["G_observation_rate"] == 75
    assert row["D_observation_rate"] == 75


def test_multiple_sensor_groups():

    data = sample_data()

    extra = data.copy()
    extra["sensor"] = "SWIR"
    extra["pot"] = 2

    detail, summary = analyze_temporal_sampling(
        pd.concat([data, extra], ignore_index=True)
    )

    assert len(detail) == 2
    assert set(summary["sensor"]) == {"VNIR", "SWIR"}


def test_empty_dataset():

    with pytest.raises(ValueError):
        analyze_temporal_sampling(
            sample_data().iloc[0:0]
        )


def test_missing_required_column():

    data = sample_data().drop(
        columns=["G_status"]
    )

    with pytest.raises(ValueError):
        analyze_temporal_sampling(data)


# ==========================================
# TEMPORAL TREND ANALYSIS TESTS
# ==========================================

def test_temporal_trend_record_count():

    result = analyze_temporal_trends(
        sample_data()
    )

    assert len(result) == 4


def test_temporal_trend_observation_rate():

    result = analyze_temporal_trends(
        sample_data()
    )

    first_day = result[
        result["dpi"] == -1
    ].iloc[0]

    assert first_day["G_observation_rate"] == 100
    assert first_day["D_observation_rate"] == 100


def test_temporal_trend_sensor_comparison():

    data = sample_data()

    extra = data.copy()
    extra["sensor"] = "SWIR"

    result = analyze_temporal_trends(
        pd.concat([data, extra], ignore_index=True)
    )

    assert set(result["sensor"]) == {"VNIR", "SWIR"}


# ==========================================
# TEMPORAL CONTINUITY TESTS
# ==========================================

def test_continuity_record_count():

    result = analyze_temporal_continuity(
        sample_data()
    )

    assert len(result) == 2


def test_continuity_detects_gaps():

    result = analyze_temporal_continuity(
        sample_data()
    )

    g_result = result[
        result["measurement"] == "G"
    ].iloc[0]

    assert g_result["missed_scheduled_points"] == 1
    assert g_result["continuity_status"] == "Gaps detected"


def test_continuity_for_D_measurement():

    result = analyze_temporal_continuity(
        sample_data()
    )

    d_result = result[
        result["measurement"] == "D"
    ].iloc[0]

    assert d_result["missed_scheduled_points"] == 1
    assert d_result["continuity_status"] == "Gaps detected"


# ==========================================
# TEMPORAL COVERAGE TESTS
# ==========================================

def test_temporal_coverage_sensor_count():

    result = analyze_temporal_coverage(
        sample_data()
    )

    assert len(result) == 1


def test_temporal_coverage_percentage():

    result = analyze_temporal_coverage(
        sample_data()
    )

    row = result.iloc[0]

    assert row["G_coverage_percentage"] == 75
    assert row["D_coverage_percentage"] == 75


def test_temporal_coverage_multiple_sensors():

    data = sample_data()

    extra = data.copy()
    extra["sensor"] = "SWIR"

    result = analyze_temporal_coverage(
        pd.concat([data, extra], ignore_index=True)
    )

    assert set(result["sensor"]) == {"VNIR", "SWIR"}


# ==========================================
# EDGE CASE TESTS
# ==========================================

def test_all_unobserved_measurement():

    data = sample_data()

    data["G_status"] = "Not sampled"

    result = analyze_temporal_continuity(data)

    g_result = result[
        result["measurement"] == "G"
    ].iloc[0]

    assert g_result["observed_days"] == 0

    assert (
        g_result["continuity_status"]
        == "Insufficient observations"
    )


def test_invalid_dpi_values():

    data = sample_data()

    data["dpi"] = ["invalid"] * 4

    with pytest.raises(ValueError):
        analyze_temporal_trends(data)
