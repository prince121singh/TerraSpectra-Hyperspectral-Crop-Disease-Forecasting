import pandas as pd
import pytest

from src.visualization import (
    load_collection_data,
    generate_visualizations,
    plot_sensor_trends,
    plot_missing_data,
    plot_sampling_heatmap,
)


@pytest.fixture
def sample_data():

    records = []

    for sensor in ["VNIR", "SWIR"]:

        for pot in ["1", "2"]:

            for treatment in ["infected", "non-infected"]:

                for dpi in [0, 4, 8]:

                    records.append({

                        "sensor": sensor,
                        "pot": pot,
                        "genotype": "EPO_67",
                        "treatment": treatment,
                        "dpi": dpi,

                        "G_count": 3,
                        "D_count": 2,

                        "G_status": "Observed",
                        "D_status": "Observed"

                    })

    return pd.DataFrame(records)


def test_load_collection_data(tmp_path, sample_data):

    file_path = tmp_path / "collection.csv"

    sample_data.to_csv(file_path, index=False)

    result = load_collection_data(file_path)

    assert len(result) == len(sample_data)
    assert "sensor" in result.columns


def test_missing_file_rejected(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_collection_data(
            tmp_path / "missing.csv"
        )


def test_empty_dataset_rejected(tmp_path):

    file_path = tmp_path / "empty.csv"

    sample = pd.DataFrame(
        columns=[
            "sensor", "pot", "genotype",
            "treatment", "dpi",
            "G_count", "D_count",
            "G_status", "D_status"
        ]
    )

    sample.to_csv(file_path, index=False)

    with pytest.raises(ValueError):

        load_collection_data(file_path)


def test_missing_columns_rejected(tmp_path):

    file_path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "sensor": ["VNIR"]
    }).to_csv(file_path, index=False)

    with pytest.raises(ValueError):

        load_collection_data(file_path)


def test_sensor_normalization(tmp_path, sample_data):

    sample_data["sensor"] = " vnir "

    file_path = tmp_path / "collection.csv"

    sample_data.to_csv(file_path, index=False)

    result = load_collection_data(file_path)

    assert set(result["sensor"]) == {"VNIR"}


def test_sensor_trends_generated(tmp_path, sample_data):

    paths = plot_sensor_trends(
        sample_data,
        tmp_path
    )

    assert len(paths) == 2

    assert all(path.exists() for path in paths)


def test_missing_data_plot_generated(tmp_path, sample_data):

    path = plot_missing_data(
        sample_data,
        tmp_path
    )

    assert path.exists()


def test_sampling_heatmap_generated(tmp_path, sample_data):

    path = plot_sampling_heatmap(
        sample_data,
        tmp_path
    )

    assert path.exists()


def test_complete_visualization_pipeline(
    tmp_path,
    sample_data
):

    paths = generate_visualizations(
        sample_data,
        tmp_path
    )

    assert len(paths) >= 8

    assert all(path.exists() for path in paths)


def test_empty_visualization_rejected(tmp_path):

    empty = pd.DataFrame()

    with pytest.raises(ValueError):

        generate_visualizations(
            empty,
            tmp_path
        )


def test_feature_visualizations(tmp_path, sample_data):

    features = pd.DataFrame({

        "sensor": ["VNIR", "SWIR"],
        "sampling_coverage_percentage": [68, 70],
        "G_mean": [2.8, 2.9],
        "D_mean": [2.7, 2.8]

    })

    paths = generate_visualizations(
        sample_data,
        tmp_path,
        features
    )

    assert len(paths) >= 10


def test_invalid_feature_columns_rejected(tmp_path):

    from src.visualization import plot_feature_coverage

    invalid_features = pd.DataFrame({
        "sensor": ["VNIR"]
    })

    with pytest.raises(ValueError):

        plot_feature_coverage(
            invalid_features,
            tmp_path
        )