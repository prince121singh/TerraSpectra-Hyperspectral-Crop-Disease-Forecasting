import pandas as pd
import pytest

from src.missing_data_analysis import (
    analyze_missing_data,
    run_analysis
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "sensor": ["VNIR", "VNIR", "SWIR", "SWIR"],
        "pot": [1, 2, 1, 2],
        "genotype": ["EPO_67", "EPO_68", "EPO_67", "EPO_68"],
        "treatment": [
            "Infected", "Non-infected",
            "Infected", "Non-infected"
        ],
        "dpi": [-1, 0, -1, 0],
        "G_count": [3, None, 3, None],
        "D_count": [3, None, 3, 3],
        "G_status": [
            "Observed", "Not sampled",
            "Observed", "Not sampled"
        ],
        "D_status": [
            "Observed", "Not sampled",
            "Observed", "Observed"
        ]
    })


def test_column_summary(sample_data):
    results = analyze_missing_data(sample_data)

    summary = results["column_summary"].set_index("column")

    assert summary.loc["G_count", "missing_count"] == 2
    assert summary.loc["D_count", "missing_count"] == 1


def test_row_missingness(sample_data):
    results = analyze_missing_data(sample_data)

    rows = results["row_summary"]

    assert rows["missing_count"].tolist() == [0, 2, 0, 1]


def test_missingness_patterns(sample_data):
    results = analyze_missing_data(sample_data)

    patterns = results["pattern_summary"].set_index(
        "missing_pattern"
    )

    assert patterns.loc["No missing values", "record_count"] == 2
    assert patterns.loc[
        "G_count + D_count", "record_count"
    ] == 1


def test_status_consistency(sample_data):
    results = analyze_missing_data(sample_data)

    consistency = results["consistency_summary"]

    assert (consistency["consistency_status"] == "PASS").all()
    assert (consistency["mismatch_count"] == 0).all()


def test_sensor_summary(sample_data):
    results = analyze_missing_data(sample_data)

    summary = results["sensor_summary"].set_index("sensor")

    assert summary.loc["VNIR", "G_missing"] == 1
    assert summary.loc["SWIR", "D_missing"] == 0


def test_missing_required_columns():
    invalid_data = pd.DataFrame({
        "sensor": ["VNIR"]
    })

    with pytest.raises(ValueError):
        analyze_missing_data(invalid_data)


def test_report_generation(sample_data, tmp_path):
    input_file = tmp_path / "collection_analysis.csv"
    output_dir = tmp_path / "reports"

    sample_data.to_csv(input_file, index=False)

    results = run_analysis(input_file, output_dir)

    assert len(results) == 6
    assert (output_dir / "missing_column_summary.csv").exists()
    assert (output_dir / "missing_row_summary.csv").exists()
    assert (output_dir / "missing_pattern_summary.csv").exists()
    assert (output_dir / "missing_status_summary.csv").exists()
    assert (output_dir / "missing_consistency_summary.csv").exists()
    assert (output_dir / "missing_sensor_summary.csv").exists()
