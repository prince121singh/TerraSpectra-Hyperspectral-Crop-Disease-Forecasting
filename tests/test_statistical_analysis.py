
import numpy as np
import pandas as pd
import pytest

from src.statistical_analysis import (
    create_pot_level_data,
    analyze_paired_sensor_comparison,
    analyze_correlations,
    analyze_distribution,
    apply_multiple_testing_correction,
    analyze_groupwise_sensor_comparison,
    analyze_bootstrap_confidence_intervals,
    create_statistical_validation_report,
)


# ============================================================
# SAMPLE DATA
# ============================================================

def sample_data():

    records = []

    for pot in range(1, 11):

        genotype = "EPO_67" if pot <= 5 else "EPO_68"
        treatment = "Control" if pot % 2 == 0 else "Infected"

        for sensor in ["VNIR", "SWIR"]:

            for dpi in [5, 10, 15]:

                if sensor == "VNIR":
                    g_count = 2.5
                    d_count = 2.0
                else:
                    g_count = 2.3
                    d_count = 1.8

                records.append({
                    "sensor": sensor,
                    "pot": pot,
                    "genotype": genotype,
                    "treatment": treatment,
                    "dpi": dpi,
                    "G_count": g_count,
                    "D_count": d_count,
                })

    return pd.DataFrame(records)


# ============================================================
# EXISTING STATISTICAL ANALYSIS TESTS
# ============================================================

def test_create_pot_level_data():

    df = sample_data()
    result = create_pot_level_data(df)

    assert not result.empty
    assert "G_mean" in result.columns
    assert "D_mean" in result.columns
    assert len(result) == 20


def test_empty_data_rejected():

    df = pd.DataFrame()

    with pytest.raises(ValueError):
        create_pot_level_data(df)


def test_missing_columns_rejected():

    df = sample_data()
    df = df.drop(columns=["G_count"])

    with pytest.raises(ValueError):
        create_pot_level_data(df)


def test_paired_sensor_comparison():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_paired_sensor_comparison(pot_data)

    assert not result.empty
    assert len(result) == 2
    assert "t_pvalue" in result.columns
    assert "wilcoxon_pvalue" in result.columns


def test_paired_difference():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_paired_sensor_comparison(pot_data)

    assert "mean_difference" in result.columns
    assert result["mean_difference"].notna().all()


def test_correlation_analysis():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_correlations(pot_data)

    assert not result.empty
    assert "pearson_r" in result.columns
    assert "spearman_rho" in result.columns


def test_distribution_analysis():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_distribution(pot_data)

    assert not result.empty
    assert "measurement" in result.columns


def test_missing_measurements_preserved():

    df = sample_data()

    df.loc[
        (df["pot"] == 1) & (df["sensor"] == "VNIR"),
        "G_count"
    ] = np.nan

    result = create_pot_level_data(df)

    assert result["G_mean"].isna().any()


def test_multiple_testing_correction():

    pot_data = create_pot_level_data(sample_data())

    comparison = analyze_paired_sensor_comparison(pot_data)

    result = apply_multiple_testing_correction(comparison)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert len(result) == len(comparison)


def test_empty_correction():

    empty_data = pd.DataFrame(columns=["t_pvalue"])

    result = apply_multiple_testing_correction(empty_data)

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_constant_measurement():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_distribution(pot_data)

    assert not result.empty


# ============================================================
# DAY 9: ADVANCED STATISTICAL ANALYSIS TESTS
# ============================================================

def test_genotype_wise_comparison():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_groupwise_sensor_comparison(
        pot_data,
        "genotype"
    )

    assert not result.empty
    assert len(result) == 4
    assert result["paired_pots"].eq(5).all()
    assert "mean_difference" in result.columns


def test_treatment_wise_comparison():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_groupwise_sensor_comparison(
        pot_data,
        "treatment"
    )

    assert not result.empty
    assert len(result) == 4
    assert result["paired_pots"].eq(5).all()


def test_invalid_group_column():

    pot_data = create_pot_level_data(sample_data())

    with pytest.raises(ValueError):

        analyze_groupwise_sensor_comparison(
            pot_data,
            "invalid_column"
        )


def test_invalid_group_type():

    pot_data = create_pot_level_data(sample_data())

    with pytest.raises(ValueError):

        analyze_groupwise_sensor_comparison(
            pot_data,
            "sensor"
        )


def test_bootstrap_confidence_intervals():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_bootstrap_confidence_intervals(
        pot_data,
        n_resamples=500,
        random_state=42
    )

    assert len(result) == 2
    assert result["paired_pots"].eq(10).all()
    assert result["bootstrap_ci_lower"].notna().all()
    assert result["bootstrap_ci_upper"].notna().all()


def test_bootstrap_reproducibility():

    pot_data = create_pot_level_data(sample_data())

    result1 = analyze_bootstrap_confidence_intervals(
        pot_data,
        n_resamples=500,
        random_state=42
    )

    result2 = analyze_bootstrap_confidence_intervals(
        pot_data,
        n_resamples=500,
        random_state=42
    )

    pd.testing.assert_frame_equal(result1, result2)


def test_invalid_bootstrap_resamples():

    pot_data = create_pot_level_data(sample_data())

    with pytest.raises(ValueError):

        analyze_bootstrap_confidence_intervals(
            pot_data,
            n_resamples=50
        )


def test_invalid_confidence_level():

    pot_data = create_pot_level_data(sample_data())

    with pytest.raises(ValueError):

        analyze_bootstrap_confidence_intervals(
            pot_data,
            confidence_level=1.5
        )


def test_statistical_validation_report():

    df = sample_data()

    pot_data = create_pot_level_data(df)

    result = create_statistical_validation_report(
        df,
        pot_data
    )

    assert not result.empty
    assert "validation" in result.columns
    assert "status" in result.columns
    assert "issue_count" in result.columns

    assert result["status"].isin(
        ["PASS", "WARNING", "FAIL"]
    ).all()


def test_validation_detects_missing_measurements():

    df = sample_data()

    df.loc[
        (df["pot"] == 1) & (df["sensor"] == "VNIR"),
        "G_count"
    ] = np.nan

    pot_data = create_pot_level_data(df)

    result = create_statistical_validation_report(
        df,
        pot_data
    )

    check = result.loc[
        result["validation"] == "Missing G measurements"
    ]

    assert not check.empty
    assert check.iloc[0]["status"] == "WARNING"
    assert check.iloc[0]["issue_count"] == 1
