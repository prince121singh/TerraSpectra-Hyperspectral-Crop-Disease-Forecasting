from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "collection_analysis.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"

FIGURE_DIR = REPORT_DIR / "figures"

REQUIRED_COLUMNS = [
    "sensor",
    "pot",
    "genotype",
    "treatment",
    "dpi",
    "G_count",
    "D_count",
]

SENSORS = ["VNIR", "SWIR"]

MEASUREMENTS = [
    "G_mean",
    "D_mean",
]


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_statistical_data(file_path=DATA_PATH):
    """
    Load and validate collection data.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    numeric_columns = [
        "G_count",
        "D_count",
        "dpi",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["sensor"] = (
        df["sensor"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    available_sensors = set(
        df["sensor"].unique()
    )

    if not set(SENSORS).issubset(available_sensors):

        raise ValueError(
            "Both VNIR and SWIR sensor records are required."
        )

    return df


# ============================================================
# 3. CREATE POT-LEVEL DATA
# ============================================================

def create_pot_level_data(df):
    """
    Aggregate repeated observations at pot + sensor level.

    Missing measurements remain NaN.
    They are not replaced with zero.
    """

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = df.copy()

    for column in [
        "G_count",
        "D_count",
        "dpi",
    ]:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    pot_data = (
        data.groupby(
            ["pot", "sensor"],
            as_index=False
        )
        .agg(
            G_mean=("G_count", "mean"),
            D_mean=("D_count", "mean"),
            dpi_mean=("dpi", "mean"),
            genotype=("genotype", "first"),
            treatment=("treatment", "first"),
        )
    )

    return pot_data


# ============================================================
# 4. PAIRED SENSOR COMPARISON
# ============================================================

def analyze_paired_sensor_comparison(pot_data):
    """
    Compare VNIR and SWIR using paired pot-level observations.
    """

    records = []

    for measurement in MEASUREMENTS:

        pivot = pot_data.pivot(
            index="pot",
            columns="sensor",
            values=measurement
        )

        if not set(SENSORS).issubset(pivot.columns):
            continue

        paired = pivot[SENSORS].dropna()

        n = len(paired)

        if n < 2:
            continue

        vnir = paired["VNIR"]
        swir = paired["SWIR"]

        difference = vnir - swir

        mean_difference = difference.mean()

        sd_difference = difference.std(ddof=1)

        standard_error = (
            sd_difference / np.sqrt(n)
        )

        critical_value = stats.t.ppf(
            0.975,
            df=n - 1
        )

        ci_lower = (
            mean_difference
            - critical_value * standard_error
        )

        ci_upper = (
            mean_difference
            + critical_value * standard_error
        )

        # PAIRED T-TEST

        if np.isclose(sd_difference, 0):

            t_statistic = np.nan
            t_pvalue = np.nan

        else:

            t_result = stats.ttest_rel(
                vnir,
                swir
            )

            t_statistic = t_result.statistic
            t_pvalue = t_result.pvalue

        # WILCOXON TEST

        if np.allclose(difference, 0):

            wilcoxon_statistic = 0.0
            wilcoxon_pvalue = 1.0

        else:

            try:

                wilcoxon_result = stats.wilcoxon(
                    vnir,
                    swir
                )

                wilcoxon_statistic = (
                    wilcoxon_result.statistic
                )

                wilcoxon_pvalue = (
                    wilcoxon_result.pvalue
                )

            except ValueError:

                wilcoxon_statistic = np.nan
                wilcoxon_pvalue = np.nan

        # COHEN'S DZ

        if sd_difference > 0:

            effect_size = (
                mean_difference / sd_difference
            )

        else:

            effect_size = np.nan

        records.append({

            "measurement": measurement,

            "paired_pots": n,

            "VNIR_mean": vnir.mean(),

            "SWIR_mean": swir.mean(),

            "mean_difference": mean_difference,

            "difference_std": sd_difference,

            "confidence_level": 0.95,

            "ci_lower": ci_lower,

            "ci_upper": ci_upper,

            "t_statistic": t_statistic,

            "t_pvalue": t_pvalue,

            "wilcoxon_statistic": wilcoxon_statistic,

            "wilcoxon_pvalue": wilcoxon_pvalue,

            "cohens_dz": effect_size,

        })

    return pd.DataFrame(records)


# ============================================================
# 5. CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(pot_data):
    """
    Calculate Pearson and Spearman correlations.

    VNIR and SWIR measurements are averaged for each pot.
    """

    data = pot_data.copy()

    for column in ["G_mean", "D_mean"]:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    pot_averages = (
        data.groupby("pot")[["G_mean", "D_mean"]]
        .mean()
        .dropna()
    )

    records = []

    if len(pot_averages) < 3:
        return pd.DataFrame(records)

    g_values = pot_averages["G_mean"]

    d_values = pot_averages["D_mean"]

    if (
        g_values.nunique() < 2
        or d_values.nunique() < 2
    ):

        pearson_r = np.nan
        pearson_p = np.nan

        spearman_rho = np.nan
        spearman_p = np.nan

    else:

        pearson = stats.pearsonr(
            g_values,
            d_values
        )

        pearson_r = pearson.statistic
        pearson_p = pearson.pvalue

        spearman = stats.spearmanr(
            g_values,
            d_values
        )

        spearman_rho = spearman.statistic
        spearman_p = spearman.pvalue

    records.append({

        "group": "All sensors - pot averages",

        "variable_1": "G_mean",

        "variable_2": "D_mean",

        "sample_size": len(pot_averages),

        "pearson_r": pearson_r,

        "pearson_pvalue": pearson_p,

        "spearman_rho": spearman_rho,

        "spearman_pvalue": spearman_p,

    })

    return pd.DataFrame(records)


# ============================================================
# 6. DISTRIBUTION ANALYSIS
# ============================================================

def analyze_distribution(pot_data):
    """
    Generate descriptive distribution statistics.
    """

    records = []

    columns = [
        "G_mean",
        "D_mean",
        "dpi_mean",
    ]

    for column in columns:

        values = pd.to_numeric(
            pot_data[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        records.append({

            "measurement": column,

            "sample_size": len(values),

            "mean": values.mean(),

            "median": values.median(),

            "std": values.std(),

            "variance": values.var(),

            "minimum": values.min(),

            "maximum": values.max(),

            "Q1": values.quantile(0.25),

            "Q3": values.quantile(0.75),

            "IQR": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),

        })

    return pd.DataFrame(records)


# ============================================================
# 7. MULTIPLE TESTING CORRECTION
# ============================================================

def apply_multiple_testing_correction(results):
    """
    Apply Benjamini-Hochberg correction to t-test p-values.
    """

    corrected = results.copy()

    if corrected.empty:

        corrected["adjusted_pvalue"] = pd.Series(
            dtype=float
        )

        corrected["significant"] = pd.Series(
            dtype=bool
        )

        return corrected

    corrected["adjusted_pvalue"] = np.nan

    corrected["significant"] = False

    valid_mask = corrected["t_pvalue"].notna()

    valid_pvalues = corrected.loc[
        valid_mask,
        "t_pvalue"
    ]

    if len(valid_pvalues) > 0:

        reject, adjusted_pvalues, _, _ = (
            multipletests(
                valid_pvalues,
                method="fdr_bh"
            )
        )

        corrected.loc[
            valid_mask,
            "adjusted_pvalue"
        ] = adjusted_pvalues

        corrected.loc[
            valid_mask,
            "significant"
        ] = reject

    return corrected


# ============================================================
# 8. DAY 9: GROUP-WISE PAIRED SENSOR COMPARISON
# ============================================================

def analyze_groupwise_sensor_comparison(
    pot_data,
    group_column
):
    """
    Compare VNIR and SWIR separately within genotype
    or treatment groups.
    """

    if group_column not in pot_data.columns:

        raise ValueError(
            f"Missing grouping column: {group_column}"
        )

    if group_column not in ["genotype", "treatment"]:

        raise ValueError(
            "group_column must be genotype or treatment."
        )

    records = []

    grouped = pot_data.groupby(
        group_column,
        dropna=True
    )

    for group_value, group_data in grouped:

        for measurement in MEASUREMENTS:

            pivot = group_data.pivot(
                index="pot",
                columns="sensor",
                values=measurement
            )

            if not set(SENSORS).issubset(pivot.columns):
                continue

            paired = pivot[SENSORS].dropna()

            n = len(paired)

            if n < 2:
                continue

            difference = (
                paired["VNIR"] - paired["SWIR"]
            )

            mean_difference = difference.mean()

            sd_difference = difference.std(ddof=1)

            if sd_difference > 0:

                test = stats.ttest_rel(
                    paired["VNIR"],
                    paired["SWIR"]
                )

                t_statistic = test.statistic
                p_value = test.pvalue

                cohens_dz = (
                    mean_difference / sd_difference
                )

            else:

                t_statistic = np.nan
                p_value = np.nan
                cohens_dz = np.nan

            records.append({

                "group_column": group_column,

                "group_value": group_value,

                "measurement": measurement,

                "paired_pots": n,

                "VNIR_mean": paired["VNIR"].mean(),

                "SWIR_mean": paired["SWIR"].mean(),

                "mean_difference": mean_difference,

                "difference_std": sd_difference,

                "t_statistic": t_statistic,

                "pvalue": p_value,

                "cohens_dz": cohens_dz,

            })

    return pd.DataFrame(records)


# ============================================================
# 9. DAY 9: BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def analyze_bootstrap_confidence_intervals(
    pot_data,
    n_resamples=2000,
    confidence_level=0.95,
    random_state=42
):
    """
    Calculate bootstrap confidence intervals for paired
    VNIR-SWIR mean differences.

    Resampling is performed on paired pot differences.
    """

    if n_resamples < 100:

        raise ValueError(
            "n_resamples must be at least 100."
        )

    if not 0 < confidence_level < 1:

        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    records = []

    rng = np.random.default_rng(
        random_state
    )

    for measurement in MEASUREMENTS:

        pivot = pot_data.pivot(
            index="pot",
            columns="sensor",
            values=measurement
        )

        if not set(SENSORS).issubset(pivot.columns):
            continue

        paired = pivot[SENSORS].dropna()

        differences = (
            paired["VNIR"] - paired["SWIR"]
        ).to_numpy()

        n = len(differences)

        if n < 2:
            continue

        bootstrap_means = np.array([

            np.mean(
                rng.choice(
                    differences,
                    size=n,
                    replace=True
                )
            )

            for _ in range(n_resamples)

        ])

        alpha = 1 - confidence_level

        lower = np.quantile(
            bootstrap_means,
            alpha / 2
        )

        upper = np.quantile(
            bootstrap_means,
            1 - alpha / 2
        )

        records.append({

            "measurement": measurement,

            "paired_pots": n,

            "mean_difference": differences.mean(),

            "bootstrap_ci_lower": lower,

            "bootstrap_ci_upper": upper,

            "confidence_level": confidence_level,

            "bootstrap_resamples": n_resamples,

        })

    return pd.DataFrame(records)


# ============================================================
# 10. DAY 9: STATISTICAL VALIDATION REPORT
# ============================================================

def create_statistical_validation_report(
    df,
    pot_data
):
    """
    Generate data-quality checks before statistical analysis.
    """

    records = []

    def add_check(
        name,
        status,
        count,
        details
    ):

        records.append({

            "validation": name,

            "status": status,

            "issue_count": count,

            "details": details,

        })

    # REQUIRED COLUMNS

    missing_columns = [
        col
        for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    add_check(
        "Required columns",
        "PASS" if not missing_columns else "FAIL",
        len(missing_columns),
        (
            "All required columns are present."
            if not missing_columns
            else f"Missing columns: {missing_columns}"
        )
    )

    # POT-SENSOR UNIQUENESS

    duplicate_count = int(
        pot_data.duplicated(
            subset=["pot", "sensor"]
        ).sum()
    )

    add_check(
        "Unique pot-sensor records",
        "PASS" if duplicate_count == 0 else "FAIL",
        duplicate_count,
        "Each pot should have one record per sensor."
    )

    # MISSING G MEASUREMENTS

    missing_g = int(
        pot_data["G_mean"].isna().sum()
    )

    add_check(
        "Missing G measurements",
        "PASS" if missing_g == 0 else "WARNING",
        missing_g,
        "Missing values are preserved as NaN."
    )

    # MISSING D MEASUREMENTS

    missing_d = int(
        pot_data["D_mean"].isna().sum()
    )

    add_check(
        "Missing D measurements",
        "PASS" if missing_d == 0 else "WARNING",
        missing_d,
        "Missing values are preserved as NaN."
    )

    # SENSOR AVAILABILITY

    available_sensors = set(
        pot_data["sensor"].unique()
    )

    missing_sensors = (
        set(SENSORS) - available_sensors
    )

    add_check(
        "Sensor availability",
        "PASS" if not missing_sensors else "FAIL",
        len(missing_sensors),
        (
            "Both VNIR and SWIR are available."
            if not missing_sensors
            else f"Missing sensors: {sorted(missing_sensors)}"
        )
    )

    # NUMERIC DATA AVAILABILITY

    for column in MEASUREMENTS:

        valid_count = int(
            pot_data[column].notna().sum()
        )

        add_check(
            f"{column} availability",
            "PASS" if valid_count > 0 else "FAIL",
            0 if valid_count > 0 else 1,
            f"Valid records: {valid_count}"
        )

    return pd.DataFrame(records)


# ============================================================
# 11. SAVE STATISTICAL CHARTS
# ============================================================

def save_statistical_charts(
    pot_data,
    correlation_data
):
    """
    Generate and save correlation heatmap and
    statistical distribution charts.
    """

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # CORRELATION HEATMAP

    correlation_columns = [
        "G_mean",
        "D_mean",
        "dpi_mean",
    ]

    correlation_matrix = (
        pot_data[correlation_columns]
        .corr(method="spearman")
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    image = ax.imshow(
        correlation_matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(
        range(len(correlation_columns))
    )

    ax.set_yticks(
        range(len(correlation_columns))
    )

    ax.set_xticklabels(
        correlation_columns
    )

    ax.set_yticklabels(
        correlation_columns
    )

    ax.set_title(
        "Spearman Correlation Heatmap"
    )

    for i in range(len(correlation_columns)):

        for j in range(len(correlation_columns)):

            value = correlation_matrix.iloc[i, j]

            label = (
                f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "correlation_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # DISTRIBUTION CHARTS

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    plot_columns = [
        "G_mean",
        "D_mean",
    ]

    for ax, column in zip(
        axes,
        plot_columns
    ):

        values = pot_data[column].dropna()

        if values.empty:

            ax.set_title(
                f"{column} - No Data"
            )

            continue

        ax.boxplot(
            values,
            patch_artist=True
        )

        ax.set_title(
            f"{column} Distribution"
        )

        ax.set_ylabel(
            "Measurement Value"
        )

        ax.set_xticks([1])

        ax.set_xticklabels([column])

        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.suptitle(
        "Statistical Distribution Analysis"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "statistical_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 12. COMPLETE STATISTICAL ANALYSIS PIPELINE
# ============================================================

def run_analysis():
    """
    Execute the complete statistical analysis pipeline.
    """

    print("\n" + "=" * 65)

    print("TERRASPECTRA ADVANCED STATISTICAL ANALYSIS")

    print("=" * 65)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # STEP 1: LOAD DATA
    # --------------------------------------------------------

    print("\n[1/10] Loading collection data...")

    df = load_statistical_data()

    print(
        f"Dataset loaded: {df.shape[0]} rows, "
        f"{df.shape[1]} columns"
    )

    # --------------------------------------------------------
    # STEP 2: POT-LEVEL AGGREGATION
    # --------------------------------------------------------

    print("\n[2/10] Creating pot-level data...")

    pot_data = create_pot_level_data(df)

    print(
        f"Pot-level records generated: {len(pot_data)}"
    )

    pot_data.to_csv(
        REPORT_DIR / "statistical_pot_level_data.csv",
        index=False
    )

    # --------------------------------------------------------
    # STEP 3: PAIRED SENSOR COMPARISON
    # --------------------------------------------------------

    print("\n[3/10] Running paired sensor comparison...")

    paired_results = (
        analyze_paired_sensor_comparison(
            pot_data
        )
    )

    paired_results.to_csv(
        REPORT_DIR / "paired_sensor_comparison.csv",
        index=False
    )

    print(
        "Paired sensor comparison saved."
    )

    # --------------------------------------------------------
    # STEP 4: CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n[4/10] Running correlation analysis...")

    correlation_results = (
        analyze_correlations(
            pot_data
        )
    )

    correlation_results.to_csv(
        REPORT_DIR / "correlation_analysis.csv",
        index=False
    )

    print(
        "Correlation analysis saved."
    )

    # --------------------------------------------------------
    # STEP 5: DISTRIBUTION ANALYSIS
    # --------------------------------------------------------

    print("\n[5/10] Running distribution analysis...")

    distribution_results = (
        analyze_distribution(
            pot_data
        )
    )

    distribution_results.to_csv(
        REPORT_DIR / "statistical_summary.csv",
        index=False
    )

    print(
        "Statistical summary saved."
    )

    # --------------------------------------------------------
    # STEP 6: MULTIPLE TESTING CORRECTION
    # --------------------------------------------------------

    print("\n[6/10] Applying multiple testing correction...")

    corrected_results = (
        apply_multiple_testing_correction(
            paired_results
        )
    )

    corrected_results.to_csv(
        REPORT_DIR / "statistical_test_results.csv",
        index=False
    )

    print(
        "Statistical test results saved."
    )

    # --------------------------------------------------------
    # STEP 7: GENOTYPE-WISE COMPARISON
    # --------------------------------------------------------

    print("\n[7/10] Running genotype-wise comparison...")

    genotype_results = (
        analyze_groupwise_sensor_comparison(
            pot_data,
            "genotype"
        )
    )

    genotype_results.to_csv(
        REPORT_DIR / "genotype_sensor_comparison.csv",
        index=False
    )

    print(
        "Genotype comparison saved."
    )

    # --------------------------------------------------------
    # STEP 8: TREATMENT-WISE COMPARISON
    # --------------------------------------------------------

    print("\n[8/10] Running treatment-wise comparison...")

    treatment_results = (
        analyze_groupwise_sensor_comparison(
            pot_data,
            "treatment"
        )
    )

    treatment_results.to_csv(
        REPORT_DIR / "treatment_sensor_comparison.csv",
        index=False
    )

    print(
        "Treatment comparison saved."
    )

    # --------------------------------------------------------
    # STEP 9: BOOTSTRAP CONFIDENCE INTERVAL
    # --------------------------------------------------------

    print("\n[9/10] Running bootstrap confidence intervals...")

    bootstrap_results = (
        analyze_bootstrap_confidence_intervals(
            pot_data,
            n_resamples=2000,
            confidence_level=0.95,
            random_state=42
        )
    )

    bootstrap_results.to_csv(
        REPORT_DIR / "bootstrap_confidence_intervals.csv",
        index=False
    )

    print(
        "Bootstrap confidence intervals saved."
    )

    # --------------------------------------------------------
    # STEP 10: VALIDATION REPORT
    # --------------------------------------------------------

    print("\n[10/10] Creating statistical validation report...")

    validation_results = (
        create_statistical_validation_report(
            df,
            pot_data
        )
    )

    validation_results.to_csv(
        REPORT_DIR / "statistical_validation_report.csv",
        index=False
    )

    print(
        "Statistical validation report saved."
    )

    # --------------------------------------------------------
    # CHART GENERATION
    # --------------------------------------------------------

    print("\nGenerating statistical charts...")

    save_statistical_charts(
        pot_data,
        correlation_results
    )

    print(
        "Statistical charts generated."
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("STATISTICAL ANALYSIS COMPLETED")

    print("=" * 65)

    print(
        f"\nOriginal records: {len(df)}"
    )

    print(
        f"Pot-level sensor records: {len(pot_data)}"
    )

    print(
        f"Unique pots: {pot_data['pot'].nunique()}"
    )

    print(
        f"Paired comparisons: {len(paired_results)}"
    )

    print(
        f"Correlation analyses: {len(correlation_results)}"
    )

    print(
        f"Genotype comparisons: {len(genotype_results)}"
    )

    print(
        f"Treatment comparisons: {len(treatment_results)}"
    )

    print(
        f"Bootstrap analyses: {len(bootstrap_results)}"
    )

    print("\nGenerated reports:")

    report_files = [
        "statistical_pot_level_data.csv",
        "paired_sensor_comparison.csv",
        "correlation_analysis.csv",
        "statistical_summary.csv",
        "statistical_test_results.csv",
        "genotype_sensor_comparison.csv",
        "treatment_sensor_comparison.csv",
        "bootstrap_confidence_intervals.csv",
        "statistical_validation_report.csv",
    ]

    for filename in report_files:

        print(f" - {filename}")

    print("\nGenerated charts:")

    print(" - correlation_heatmap.png")

    print(" - statistical_distribution.png")

    print("\nOutput directory:")

    print(REPORT_DIR)

    print("\n" + "=" * 65)


# ============================================================
# MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_analysis()