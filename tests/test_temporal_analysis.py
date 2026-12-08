import pandas as pd
import pytest

from src.temporal_analysis import analyze_temporal_sampling


def sample_data():
    return pd.DataFrame({
        "sensor": ["VNIR"] * 4,
        "pot": [1, 1, 1, 1],
        "dpi": [-1, 0, 4, 5],
        "G_status": [
            "Observed", "Observed",
            "Not sampled", "Observed"
        ],
        "D_status": [
            "Observed", "Not sampled",
            "Observed", "Observed"
        ],
    })


def test_temporal_detail_record_count():
    detail, summary = analyze_temporal_sampling(sample_data())

    assert len(detail) == 1
    assert len(summary) == 1


def test_G_observation_gap():
    detail, _ = analyze_temporal_sampling(sample_data())

    row = detail.iloc[0]

    assert row["G_observed_days"] == 3
    assert row["G_maximum_observation_gap"] == 5


def test_D_observation_gap():
    detail, _ = analyze_temporal_sampling(sample_data())

    row = detail.iloc[0]

    assert row["D_observed_days"] == 3
    assert row["D_maximum_observation_gap"] == 5


def test_observation_rate():
    detail, _ = analyze_temporal_sampling(sample_data())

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
        analyze_temporal_sampling(sample_data().iloc[0:0])


def test_missing_required_column():
    data = sample_data().drop(columns=["G_status"])

    with pytest.raises(ValueError):
        analyze_temporal_sampling(data)
