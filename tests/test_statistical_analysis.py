import numpy as np
import pandas as pd
import pytest

from src.statistical_analysis import (
    create_pot_level_data,
    analyze_paired_sensor_comparison,
    analyze_correlations,
    analyze_distribution,
    apply_multiple_testing_correction,
)


def sample_data():

    records = []

    for pot in range(1, 11):

        for sensor in ["VNIR", "SWIR"]:

            for dpi in [5, 10, 15]:

                records.append({
                    "pot": pot,
                    "sensor": sensor,
                    "genotype": "EPO_67",
                    "treatment": "Control",
                    "dpi": dpi,
                    "G_count": 2.5 if sensor == "VNIR" else 2.3,
                    "D_count": 2.0 if sensor == "VNIR" else 1.8,
                })

    return pd.DataFrame(records)


def test_create_pot_level_data():

    result = create_pot_level_data(sample_data())

    assert len(result) == 20
    assert "G_mean" in result.columns
    assert "D_mean" in result.columns


def test_empty_data_rejected():

    with pytest.raises(ValueError):

        create_pot_level_data(
            pd.DataFrame()
        )


def test_missing_columns_rejected():

    with pytest.raises(ValueError):

        create_pot_level_data(
            pd.DataFrame({"pot": [1]})
        )


def test_paired_sensor_comparison():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_paired_sensor_comparison(
        pot_data
    )

    assert len(result) == 2
    assert result["paired_pots"].eq(10).all()


def test_paired_difference():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_paired_sensor_comparison(
        pot_data
    )

    assert result["mean_difference"].notna().all()


def test_correlation_analysis():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_correlations(pot_data)

    assert len(result) == 1
    assert "pearson_r" in result.columns
    assert "spearman_rho" in result.columns


def test_distribution_analysis():

    pot_data = create_pot_level_data(sample_data())

    result = analyze_distribution(pot_data)

    assert len(result) == 3
    assert "median" in result.columns
    assert "variance" in result.columns


def test_missing_measurements_preserved():

    df = sample_data()

    df.loc[
        (df["pot"] == 1)
        & (df["sensor"] == "VNIR"),
        "G_count"
    ] = np.nan

    result = create_pot_level_data(df)

    value = result.loc[
        (result["pot"] == 1)
        & (result["sensor"] == "VNIR"),
        "G_mean"
    ].iloc[0]

    assert pd.isna(value)


def test_multiple_testing_correction():

    results = pd.DataFrame({
        "t_pvalue": [0.001, 0.02, 0.8]
    })

    corrected = apply_multiple_testing_correction(
        results
    )

    assert "adjusted_pvalue" in corrected.columns

    assert (
        corrected["adjusted_pvalue"].notna().all()
    )


def test_empty_correction():

    results = pd.DataFrame({
        "t_pvalue": []
    })

    corrected = apply_multiple_testing_correction(
        results
    )

    assert "adjusted_pvalue" in corrected.columns


def test_constant_measurement():

    df = sample_data()

    df["G_count"] = 3
    df["D_count"] = 3

    pot_data = create_pot_level_data(df)

    result = analyze_correlations(pot_data)

    assert len(result) == 1