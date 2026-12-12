
import pandas as pd
import pytest

from src.collection_quality import (
    analyze_sensor_performance,
    analyze_genotypes,
    analyze_treatments,
    generate_quality_summary,
    validate_collection_integrity,
)


# ============================================================
# SAMPLE DATA FOR EXISTING TESTS
# ============================================================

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


# ============================================================
# EXISTING TESTS
# ============================================================

def test_sensor_analysis():
    data = sample_features()

    result = analyze_sensor_performance(data)

    assert len(result) == 2
    assert set(result["sensor"]) == {"VNIR", "SWIR"}


def test_sensor_coverage_calculation():
    data = sample_features()

    result = analyze_sensor_performance(data)

    vnir = result[result["sensor"] == "VNIR"].iloc[0]

    assert vnir["total_pots"] == 2
    assert vnir["total_leaves"] == 22
    assert vnir["average_sampling_coverage"] == 70


def test_genotype_analysis():
    data = sample_features()

    result = analyze_genotypes(data)

    assert len(result) == 2
    assert set(result["genotype"]) == {"EPO_67", "EPO_68"}


def test_treatment_analysis():
    data = sample_features()

    result = analyze_treatments(data)

    assert len(result) == 2
    assert set(result["treatment"]) == {
        "Infected",
        "Non-infected",
    }


def test_quality_summary():
    data = sample_features()

    result = generate_quality_summary(data)

    assert result["total_records"].iloc[0] == 3
    assert result["technical_missing_measurements"].iloc[0] == 2
    assert result["observed_measurements"].iloc[0] == 23
    assert result["possible_measurements"].iloc[0] == 30

    assert (
        result["overall_sampling_coverage_percentage"].iloc[0]
        == pytest.approx(76.67, abs=0.01)
    )


def test_quality_summary_unique_categories():
    data = sample_features()

    result = generate_quality_summary(data)

    assert result["unique_sensors"].iloc[0] == 2
    assert result["unique_genotypes"].iloc[0] == 2
    assert result["unique_treatments"].iloc[0] == 2


def test_advanced_sensor_statistics():
    data = sample_features()

    data["total_sampling_days"] = [10, 10, 10]
    data["G_observed_days"] = [8, 6, 9]
    data["D_observed_days"] = [7, 5, 8]

    result = analyze_sensor_performance(data)

    assert len(result) == 2

    vnir = result[result["sensor"] == "VNIR"].iloc[0]
    swir = result[result["sensor"] == "SWIR"].iloc[0]

    assert vnir["unique_genotypes"] == 2
    assert vnir["unique_treatments"] == 2

    assert vnir["G_observation_coverage_percentage"] == 70
    assert vnir["D_observation_coverage_percentage"] == 60

    assert swir["G_observation_coverage_percentage"] == 90
    assert swir["D_observation_coverage_percentage"] == 80


# ============================================================
# SAMPLE DATA FOR COLLECTION INTEGRITY VALIDATION
# ============================================================

def integrity_sample_features():
    return pd.DataFrame({
        "sensor": ["VNIR", "SWIR"],
        "pot": [1, 1],
        "genotype": ["EPO_68", "EPO_67"],
        "treatment": ["Infected", "Non-infected"],

        "total_sampling_days": [18, 18],

        "total_G_leaves": [10, 12],
        "total_D_leaves": [5, 6],
        "total_leaves": [15, 18],

        "G_observed_days": [10, 12],
        "D_observed_days": [8, 9],

        "G_not_sampled_days": [8, 6],
        "D_not_sampled_days": [10, 9],

        "G_technical_missing": [0, 0],
        "D_technical_missing": [0, 0],

        "observed_measurements": [18, 21],
        "possible_measurements": [36, 36],

        "sampling_coverage_percentage": [50.0, 58.33],

        "first_observation_dpi": [-1, -1],
        "last_observation_dpi": [20, 20],
    })


# ============================================================
# NEW COLLECTION INTEGRITY VALIDATION TESTS
# ============================================================

def test_collection_integrity_passes_valid_data():
    data = integrity_sample_features()

    result = validate_collection_integrity(data)

    assert len(result) == 12
    assert (result["status"] == "PASS").all()
    assert (result["issue_count"] == 0).all()


def test_collection_integrity_detects_missing_values():
    data = integrity_sample_features()

    data.loc[0, "genotype"] = None

    result = validate_collection_integrity(data)

    check = result[result["check"] == "Missing values"]

    assert check.iloc[0]["status"] == "FAIL"


def test_collection_integrity_detects_duplicates():
    data = integrity_sample_features()

    data.loc[1, "sensor"] = data.loc[0, "sensor"]
    data.loc[1, "pot"] = data.loc[0, "pot"]

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Duplicate sensor-pot records"
    ]

    assert check.iloc[0]["status"] == "FAIL"
    assert check.iloc[0]["issue_count"] == 1


def test_collection_integrity_detects_negative_counts():
    data = integrity_sample_features()

    data.loc[0, "total_G_leaves"] = -5

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Non-negative measurements"
    ]

    assert check.iloc[0]["status"] == "FAIL"


def test_collection_integrity_detects_invalid_coverage():
    data = integrity_sample_features()

    data.loc[0, "sampling_coverage_percentage"] = 120

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Coverage percentage range"
    ]

    assert check.iloc[0]["status"] == "FAIL"


def test_collection_integrity_detects_measurement_errors():
    data = integrity_sample_features()

    data.loc[0, "observed_measurements"] = 40

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Measurement consistency"
    ]

    assert check.iloc[0]["status"] == "FAIL"


def test_collection_integrity_detects_leaf_mismatch():
    data = integrity_sample_features()

    data.loc[0, "total_leaves"] = 100

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Leaf total consistency"
    ]

    assert check.iloc[0]["status"] == "FAIL"


def test_collection_integrity_detects_observation_mismatch():
    data = integrity_sample_features()

    data.loc[0, "G_observed_days"] = 5

    result = validate_collection_integrity(data)

    check = result[
        result["check"] == "Observation day consistency"
    ]

    assert check.iloc[0]["status"] == "FAIL"
