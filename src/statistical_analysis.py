from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.multitest import multipletests


# ============================================================
# PROJECT PATHS AND CONFIGURATION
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
# 1. LOAD AND VALIDATE DATA
# ============================================================

def load_statistical_data(file_path=DATA_PATH):
    """
    Load and validate collection data for statistical analysis.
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

    available_sensors = set(df["sensor"].unique())

    if not set(SENSORS).issubset(available_sensors):
        raise ValueError(
            "Both VNIR and SWIR sensor records are required."
        )

    return df


# ============================================================
# 2. CREATE POT-LEVEL DATA
# ============================================================

def create_pot_level_data(df):
    """
    Aggregate repeated observations at pot + sensor level.

    Missing measurements remain NaN.
    They are not replaced with zero.
    """

    required = [
        "pot",
        "sensor",
        "genotype",
        "treatment",
        "dpi",
        "G_count",
        "D_count",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = df.copy()

    data["G_count"] = pd.to_numeric(
        data["G_count"],
        errors="coerce"
    )

    data["D_count"] = pd.to_numeric(
        data["D_count"],
        errors="coerce"
    )

    data["dpi"] = pd.to_numeric(
        data["dpi"],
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
# 3. PAIRED SENSOR COMPARISON
# ============================================================

def analyze_paired_sensor_comparison(pot_data):
    """
    Compare VNIR and SWIR using paired pot-level observations.

    VNIR and SWIR measurements from the same pot are treated
    as paired observations.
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

        # ----------------------------------------------------
        # 95% CONFIDENCE INTERVAL
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # PAIRED T-TEST
        # ----------------------------------------------------

        if np.isclose(sd_difference, 0):

            # Identical differences have zero variance.
            # The t-statistic is undefined in this situation.
            t_statistic = np.nan
            t_pvalue = np.nan

        else:

            t_result = stats.ttest_rel(
                vnir,
                swir
            )

            t_statistic = t_result.statistic
            t_pvalue = t_result.pvalue

        # ----------------------------------------------------
        # WILCOXON SIGNED-RANK TEST
        # ----------------------------------------------------

        if np.allclose(difference, 0):

            # No paired differences.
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

        # ----------------------------------------------------
        # COHEN'S DZ EFFECT SIZE
        # ----------------------------------------------------

        if sd_difference > 0:

            effect_size = (
                mean_difference / sd_difference
            )

        else:

            effect_size = np.nan

        # ----------------------------------------------------
        # SAVE RESULTS
        # ----------------------------------------------------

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
# 4. CORRELATION ANALYSIS
# ============================================================

def analyze_correlations(pot_data):
    """
    Calculate Pearson and Spearman correlations.

    First, VNIR and SWIR measurements are averaged for each pot.
    This avoids treating repeated sensor observations from
    the same pot as independent samples.
    """

    data = pot_data.copy()

    data["G_mean"] = pd.to_numeric(
        data["G_mean"],
        errors="coerce"
    )

    data["D_mean"] = pd.to_numeric(
        data["D_mean"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # AGGREGATE TO ONE ROW PER POT
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # CHECK CONSTANT INPUT
    # --------------------------------------------------------

    if (
        g_values.nunique() < 2
        or d_values.nunique() < 2
    ):

        pearson_r = np.nan
        pearson_p = np.nan

        spearman_rho = np.nan
        spearman_p = np.nan

    else:

        # ----------------------------------------------------
        # PEARSON CORRELATION
        # ----------------------------------------------------

        pearson = stats.pearsonr(
            g_values,
            d_values
        )

        pearson_r = pearson.statistic

        pearson_p = pearson.pvalue

        # ----------------------------------------------------
        # SPEARMAN CORRELATION
        # ----------------------------------------------------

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
# 5. DISTRIBUTION ANALYSIS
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
# 6. MULTIPLE TESTING CORRECTION
# ============================================================

def apply_multiple_testing_correction(results):
    """
    Apply Benjamini-Hochberg correction to t-test p-values.
    """

    corrected = results.copy()

    if corrected.empty:
        corrected["adjusted_pvalue"] = pd.Series(dtype=float)
        corrected["significant"] = pd.Series(dtype=bool)

        return corrected

    corrected["adjusted_pvalue"] = np.nan

    corrected["significant"] = False

    valid_mask = (
        corrected["t_pvalue"].notna()
    )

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
# 7. SAVE STATISTICAL CHARTS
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

    # --------------------------------------------------------
    # CORRELATION HEATMAP
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # STATISTICAL DISTRIBUTION
    # --------------------------------------------------------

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
# 8. COMPLETE STATISTICAL ANALYSIS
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
    # LOAD DATA
    # --------------------------------------------------------

    print("\n[1/7] Loading collection data...")

    df = load_statistical_data()

    print(
        f"Dataset loaded: {df.shape[0]} rows, "
        f"{df.shape[1]} columns"
    )

    # --------------------------------------------------------
    # POT-LEVEL AGGREGATION
    # --------------------------------------------------------

    print("\n[2/7] Creating pot-level data...")

    pot_data = create_pot_level_data(df)

    print(
        f"Pot-level records generated: {len(pot_data)}"
    )

    # --------------------------------------------------------
    # PAIRED SENSOR COMPARISON
    # --------------------------------------------------------

    print("\n[3/7] Running paired sensor comparison...")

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
    # CORRELATION ANALYSIS
    # --------------------------------------------------------

    print("\n[4/7] Running correlation analysis...")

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
    # DISTRIBUTION ANALYSIS
    # --------------------------------------------------------

    print("\n[5/7] Running distribution analysis...")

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
    # MULTIPLE TESTING CORRECTION
    # --------------------------------------------------------

    print("\n[6/7] Applying multiple testing correction...")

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
    # CHART GENERATION
    # --------------------------------------------------------

    print("\n[7/7] Generating statistical charts...")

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

    print("\nGenerated reports:")

    print(" - statistical_summary.csv")

    print(" - statistical_test_results.csv")

    print(" - correlation_analysis.csv")

    print(" - paired_sensor_comparison.csv")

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