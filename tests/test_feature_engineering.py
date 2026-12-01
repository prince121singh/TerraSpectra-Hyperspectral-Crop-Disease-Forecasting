import pandas as pd
import pytest

from src.feature_engineering import create_collection_features


def sample_collection_data():
    return pd.DataFrame({
        "sensor": ["VNIR", "VNIR", "VNIR", "SWIR"],
        "pot": ["01", "01", "01", "02"],
        "genotype": ["EPO_68", "EPO_68", "EPO_68", "EPO_67"],
        "treatment": ["Infected", "Infected", "Infected", "Non-infected"],
        "dpi": [-1, 0, 4, -1],
        "G_count": [3, 2, 3, 2],
        "D_count": [3, None, 2, 3],
        "G_status": ["Observed", "Observed", "Observed", "Observed"],
        "D_status": ["Observed", "Not sampled", "Observed", "Observed"],
    })


def test_feature_record_count():
    result = create_collection_features(sample_collection_data())
    assert len(result) == 2


def test_sensor_and_pot_grouping():
    result = create_collection_features(sample_collection_data())
    assert set(result["sensor"]) == {"VNIR", "SWIR"}


def test_total_leaf_calculation():
    result = create_collection_features(sample_collection_data())
    vnir = result[result["sensor"] == "VNIR"].iloc[0]

    assert vnir["total_G_leaves"] == 8
    assert vnir["total_D_leaves"] == 5
    assert vnir["total_leaves"] == 13


def test_sampling_coverage():
    result = create_collection_features(sample_collection_data())
    vnir = result[result["sensor"] == "VNIR"].iloc[0]

    assert vnir["observed_measurements"] == 5
    assert vnir["possible_measurements"] == 6
    assert vnir["sampling_coverage_percentage"] == pytest.approx(83.33, abs=0.01)


def test_sampling_day_range():
    result = create_collection_features(sample_collection_data())
    vnir = result[result["sensor"] == "VNIR"].iloc[0]

    assert vnir["first_observation_dpi"] == -1
    assert vnir["last_observation_dpi"] == 4
    assert vnir["total_sampling_days"] == 3


def test_empty_dataset_rejected():
    with pytest.raises(ValueError):
        create_collection_features(pd.DataFrame())


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        create_collection_features(pd.DataFrame({"sensor": ["VNIR"]}))