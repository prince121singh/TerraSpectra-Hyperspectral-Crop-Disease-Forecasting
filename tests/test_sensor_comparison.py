import pandas as pd
import pytest

from src.sensor_comparison import (
    analyze_measurement_summary,
    analyze_status_distribution,
    analyze_group_comparison,
    analyze_dpi_comparison,
    analyze_sensor_comparison,
    load_sensor_data,
    run_analysis
)


def sample_data():

    return pd.DataFrame({
        "sensor": ["VNIR", "VNIR", "SWIR", "SWIR"],
        "pot": ["1", "2", "1", "2"],
        "genotype": ["A", "B", "A", "B"],
        "treatment": [
            "infected", "non-infected",
            "infected", "non-infected"
        ],
        "dpi": [1, 2, 1, 2],
        "G_count": [3, 2, 3, 2],
        "D_count": [2, None, 2, 1],
        "G_status": [
            "Observed", "Observed",
            "Observed", "Observed"
        ],
        "D_status": [
            "Observed", "Not sampled",
            "Observed", "Observed"
        ]
    })


def test_measurement_summary():

    result = analyze_measurement_summary(sample_data())

    assert len(result) == 4
    assert set(result["sensor"]) == {"VNIR", "SWIR"}


def test_status_distribution():

    result = analyze_status_distribution(sample_data())

    assert not result.empty
    assert "percentage" in result.columns


def test_genotype_comparison():

    result = analyze_group_comparison(
        sample_data(), "genotype"
    )

    assert len(result) == 4
    assert "G_mean" in result.columns


def test_treatment_comparison():

    result = analyze_group_comparison(
        sample_data(), "treatment"
    )

    assert len(result) == 4
    assert "D_mean" in result.columns


def test_dpi_comparison():

    result = analyze_dpi_comparison(sample_data())

    assert len(result) == 4
    assert "dpi" in result.columns


def test_complete_comparison():

    result = analyze_sensor_comparison(sample_data())

    assert len(result) == 5
    assert "measurement_summary" in result
    assert "status_distribution" in result


def test_empty_data():

    with pytest.raises(ValueError):

        analyze_sensor_comparison(
            pd.DataFrame()
        )


def test_missing_columns():

    with pytest.raises(ValueError):

        analyze_sensor_comparison(
            pd.DataFrame({"sensor": ["VNIR"]})
        )


def test_dataset_loading(tmp_path):

    data = sample_data()

    file_path = tmp_path / "sample.csv"
    data.to_csv(file_path, index=False)

    result = load_sensor_data(file_path)

    assert len(result) == 4
    assert set(result["sensor"]) == {"VNIR", "SWIR"}


def test_report_generation(tmp_path):

    data_path = tmp_path / "collection.csv"
    report_dir = tmp_path / "reports"
    figure_dir = tmp_path / "figures"

    sample_data().to_csv(data_path, index=False)

    run_analysis(
        data_path=data_path,
        report_dir=report_dir,
        figure_dir=figure_dir
    )

    assert len(list(report_dir.glob("sensor_*.csv"))) == 5
    assert len(list(figure_dir.glob("*.png"))) == 4
