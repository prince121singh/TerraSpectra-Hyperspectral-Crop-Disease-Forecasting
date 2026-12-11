import pandas as pd
import pytest

from src.collection_quality import (
    analyze_sensor_performance,
    analyze_genotypes,
    analyze_treatments,
    generate_quality_summary,
)


def sample_features():
    return pd.DataFrame({
        "sensor": ["VNIR", "VNIR", "SWIR"],
        "pot": ["01", "02", "01"],
        "genotype": ["EPO_68", "EPO_67", "EPO_68"],
        "treatment": ["Infected", "Non-infected", "Infected"],
        "total_leaves": [10, 12, 8],
        "sampling_coverage_percentage": [80, 60, 90],
        "observed_measurements": [8, 6, 9],
        "possible_measurements": [10, 10, 10],
        "G_technical_missing": [0, 1, 0],
        "D_technical_missing": [0, 0, 1],
    })


def test_sensor_analysis():
    result = analyze_sensor_performance(sample_features())

    assert len(result) == 2
    assert set(result["sensor"]) == {"VNIR", "SWIR"}


def test_sensor_coverage_calculation():
    result = analyze_sensor_performance(sample_features())

    vnir = result[result["sensor"] == "VNIR"].iloc[0]

    assert vnir["total_pots"] == 2
    assert vnir["total_leaves"] == 22
    assert vnir["overall_coverage_percentage"] == 70


def test_genotype_analysis():
    result = analyze_genotypes(sample_features())

    assert len(result) == 2
    assert set(result["genotype"]) == {"EPO_67", "EPO_68"}


def test_treatment_analysis():
    result = analyze_treatments(sample_features())

    assert len(result) == 2
    assert set(result["treatment"]) == {
        "Infected",
        "Non-infected",
    }


def test_quality_summary():
    result = generate_quality_summary(sample_features())

    assert result.loc[0, "total_records"] == 3
    assert result.loc[0, "technical_missing_measurements"] == 2
    assert result.loc[0, "observed_measurements"] == 23
    assert result.loc[0, "possible_measurements"] == 30
    assert result.loc[0, "overall_sampling_coverage_percentage"] == pytest.approx(76.67, abs=0.01)


def test_quality_summary_unique_categories():
    result = generate_quality_summary(sample_features())

    assert result.loc[0, "unique_sensors"] == 2
    assert result.loc[0, "unique_genotypes"] == 2
    assert result.loc[0, "unique_treatments"] == 2


def test_advanced_sensor_statistics():

    data = sample_features()

    data["total_sampling_days"] = [10, 10, 10]
    data["G_observed_days"] = [8, 6, 9]
    data["D_observed_days"] = [7, 5, 8]

    result = analyze_sensor_performance(data)

    vnir = result[result["sensor"] == "VNIR"].iloc[0]
    swir = result[result["sensor"] == "SWIR"].iloc[0]

    assert vnir["unique_genotypes"] == 2
    assert vnir["unique_treatments"] == 2

    assert vnir["G_observation_coverage_percentage"] == 70
    assert vnir["D_observation_coverage_percentage"] == 60

    assert swir["G_observation_coverage_percentage"] == 90
    assert swir["D_observation_coverage_percentage"] == 80

    assert vnir["G_technical_missing"] == 1
    assert swir["D_technical_missing"] == 1