from pathlib import Path
from io import BytesIO
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="TerraSpectra | Research Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "collection_analysis.csv"
)


# =========================================================
# DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #07111f;
    color: #edf5ff;
}

[data-testid="stAppViewContainer"] {
    background-color: #07111f;
}

[data-testid="stHeader"] {
    background-color: #07111f;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #10243a;
    border-right: 1px solid #263a50;
}

[data-testid="stSidebar"] * {
    color: #e8f2ff;
}

h1, h2, h3, h4 {
    color: #f1f7ff !important;
}

p, label {
    color: #d1deed;
}

[data-testid="stCaptionContainer"] {
    color: #9aacc2;
}

[data-testid="stMetric"] {
    background-color: #11243a;
    border: 1px solid #263d54;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #a8bbd0 !important;
}

[data-testid="stMetricValue"] {
    color: #5eead4 !important;
}

button[data-baseweb="tab"] {
    color: #bdcde0;
    font-weight: 700;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #5eead4;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #087f78;
    color: white;
    border: 1px solid #2dd4bf;
    border-radius: 9px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #0b9b8d;
    color: white;
    border-color: #5eead4;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263d54;
    border-radius: 12px;
}

[data-baseweb="select"] > div {
    background-color: #14283e;
    border-color: #344b63;
}

hr {
    border-color: #263d54;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

.stProgress > div > div > div {
    background-color: #2dd4bf;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data(show_spinner=False)
def load_data(file_path):

    path = Path(file_path)

    if not path.exists():
        return None

    data = pd.read_csv(path)

    required_columns = [
        "dpi",
        "sensor",
        "treatment",
        "genotype",
        "G_status",
        "D_status",
        "G_count",
        "D_count"
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    for column in [
        "dpi",
        "G_count",
        "D_count"
    ]:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    for column in [
        "sensor",
        "treatment",
        "genotype",
        "G_status",
        "D_status"
    ]:

        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
        )

    data["treatment_norm"] = (
        data["treatment"]
        .str.lower()
        .str.strip()
    )

    return data


try:

    df = load_data(str(DATA_PATH))

except Exception as error:

    st.error(f"Dataset error: {error}")
    st.stop()


if df is None:

    st.error("Collection dataset not found.")

    st.code(str(DATA_PATH))

    st.info(
        "Run the collection analysis script "
        "to generate the processed dataset."
    )

    st.stop()


if df.empty:

    st.error("The dataset contains no records.")
    st.stop()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def section(title, subtitle=None):

    st.markdown("---")

    st.subheader(title)

    if subtitle:
        st.caption(subtitle)


def chart_layout(fig, height=380):

    fig.update_layout(

        template="plotly_dark",

        height=height,

        paper_bgcolor="#101d2e",

        plot_bgcolor="#101d2e",

        font=dict(
            color="#e5efff",
            size=12
        ),

        margin=dict(
            l=30,
            r=25,
            t=65,
            b=45
        ),

        title_font=dict(
            size=17,
            color="#5eead4"
        ),

        legend=dict(
            orientation="h",
            y=1.12,
            x=0
        )

    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#26384e",
        zeroline=False
    )

    return fig


def acquisition_quality(series):

    observed = int(
        series.eq("Observed").sum()
    )

    technical = int(
        series.eq("Technical missing").sum()
    )

    denominator = observed + technical

    if denominator == 0:
        return 0.0

    return observed / denominator * 100


def build_quality_report(data):

    checks = []

    def add_check(name, issue_count):

        checks.append({

            "Validation Check": name,

            "Issues Found": int(issue_count),

            "Status": (
                "PASS"
                if issue_count == 0
                else "WARNING"
            )

        })

    # 1. Missing values

    missing_count = int(
        data.isna().sum().sum()
    )

    add_check(
        "Missing Values",
        missing_count
    )

    # 2. Duplicate collection records

    identifier_columns = [

        column

        for column in [
            "sensor",
            "pot",
            "side",
            "leaf",
            "dpi"
        ]

        if column in data.columns

    ]

    if identifier_columns:

        duplicate_count = int(
            data.duplicated(
                subset=identifier_columns
            ).sum()
        )

    else:

        duplicate_count = int(
            data.duplicated().sum()
        )

    add_check(
        "Duplicate Collection Records",
        duplicate_count
    )

    # 3. Negative measurements

    negative_count = int(
        (data["G_count"] < 0).sum()
        +
        (data["D_count"] < 0).sum()
    )

    add_check(
        "Negative Measurements",
        negative_count
    )

    # 4. Invalid DPI values

    valid_dpi = {

        -1, 0, 4, 5, 6, 7, 8,

        10, 11, 12, 13, 14, 15,

        16, 17, 18, 19, 20

    }

    invalid_dpi = int(
        (
            ~data["dpi"].isin(valid_dpi)
        ).sum()
    )

    add_check(
        "Invalid DPI Values",
        invalid_dpi
    )

    # 5. Invalid acquisition statuses

    valid_status = {

        "Observed",

        "Not sampled",

        "Technical missing"

    }

    invalid_status = (

        ~data["G_status"].isin(valid_status)

    ).sum() + (

        ~data["D_status"].isin(valid_status)

    ).sum()

    add_check(
        "Invalid Acquisition Status",
        invalid_status
    )

    # 6. Invalid treatment labels

    treatment = (
        data["treatment"]
        .astype("string")
        .str.lower()
        .str.strip()
    )

    valid_treatment = (

        treatment.str.contains(
            "infect",
            na=False
        )
        |
        treatment.str.contains(
            "control|healthy",
            regex=True,
            na=False
        )

    )

    invalid_treatment = int(
        (~valid_treatment).sum()
    )

    add_check(
        "Invalid Treatment Labels",
        invalid_treatment
    )

    return pd.DataFrame(checks)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🌾 TerraSpectra")

    st.caption("RESEARCH INTELLIGENCE PLATFORM")

    st.divider()

    st.subheader("Data Filters")

    sensor_options = sorted(
        df["sensor"].dropna().unique().tolist()
    )

    treatment_options = sorted(
        df["treatment"].dropna().unique().tolist()
    )

    genotype_options = sorted(
        df["genotype"].dropna().unique().tolist()
    )

    selected_sensors = st.multiselect(
        "Sensor",
        sensor_options,
        default=sensor_options
    )

    selected_treatments = st.multiselect(
        "Treatment",
        treatment_options,
        default=treatment_options
    )

    selected_genotypes = st.multiselect(
        "Genotype",
        genotype_options,
        default=genotype_options
    )

    st.divider()

    st.subheader("Dataset Information")

    st.metric(
        "Total Records",
        f"{len(df):,}"
    )

    st.metric(
        "Sensors",
        len(sensor_options)
    )

    st.metric(
        "Genotypes",
        len(genotype_options)
    )

    st.divider()

    st.caption(
        "This project analyses collection metadata "
        "and acquisition patterns. It is not a "
        "validated disease prediction system."
    )


# =========================================================
# FILTER DATA
# =========================================================

filtered = df[

    df["sensor"].isin(selected_sensors)

    & df["treatment"].isin(selected_treatments)

    & df["genotype"].isin(selected_genotypes)

].copy()


if filtered.empty:

    st.warning(
        "No data found for the selected filters. "
        "Please change your filters."
    )

    st.stop()


# =========================================================
# HERO SECTION
# =========================================================

st.title("🌾 TerraSpectra")

st.markdown(
    "## Hyperspectral Crop Research & Collection Analytics"
)

st.write(
    "An interactive research dashboard for exploring "
    "wheat collection metadata, sensor acquisition "
    "patterns, treatment distribution and genotype "
    "observations."
)

st.caption(
    "RESEARCH DOMAIN  |  WHEAT SEPTORIA  |  VNIR + SWIR"
)

st.info(
    "Research scope: Collection metadata analytics. "
    "The available VNIR/SWIR files contain collection "
    "counts and acquisition statuses, not spectral "
    "image cubes or spectral-band measurements."
)


# =========================================================
# METRICS
# =========================================================

treatment_norm = filtered["treatment_norm"]

infected_mask = (

    treatment_norm.str.contains(
        "infect",
        na=False
    )

    &

    ~treatment_norm.str.contains(
        "non.?infect",
        regex=True,
        na=False
    )

)

non_infected_mask = (

    treatment_norm.str.contains(
        "non.?infect|control|healthy",
        regex=True,
        na=False
    )

)

total_records = len(filtered)

infected = int(
    infected_mask.sum()
)

non_infected = int(
    non_infected_mask.sum()
)

sensor_count = filtered["sensor"].nunique()

genotype_count = filtered["genotype"].nunique()

dpi_count = filtered["dpi"].nunique()

observed_g = int(
    filtered["G_status"].eq("Observed").sum()
)

observed_d = int(
    filtered["D_status"].eq("Observed").sum()
)

technical_g = int(
    filtered["G_status"].eq("Technical missing").sum()
)

technical_d = int(
    filtered["D_status"].eq("Technical missing").sum()
)

not_sampled_g = int(
    filtered["G_status"].eq("Not sampled").sum()
)

not_sampled_d = int(
    filtered["D_status"].eq("Not sampled").sum()
)

g_quality = acquisition_quality(
    filtered["G_status"]
)

d_quality = acquisition_quality(
    filtered["D_status"]
)


section(
    "Research Overview",
    "Key performance indicators from the active dataset selection."
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Collection Records",
    f"{total_records:,}"
)

c2.metric(
    "Infected Records",
    f"{infected:,}"
)

c3.metric(
    "Non-infected Records",
    f"{non_infected:,}"
)

c4.metric(
    "Sensor Platforms",
    sensor_count
)


c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "G Observed",
    f"{observed_g:,}"
)

c6.metric(
    "D Observed",
    f"{observed_d:,}"
)

c7.metric(
    "Genotypes",
    genotype_count
)

c8.metric(
    "DPI Values",
    dpi_count
)


# =========================================================
# ACQUISITION QUALITY
# =========================================================

section(
    "Acquisition Quality",
    "Observed entries and acquisition completeness."
)

q1, q2 = st.columns(2)

with q1:

    st.markdown("### G Acquisition")

    st.metric(
        "Completeness",
        f"{g_quality:.1f}%"
    )

    st.progress(g_quality / 100)

    st.write(f"Observed: {observed_g:,}")

    st.write(f"Not sampled: {not_sampled_g:,}")

    st.write(f"Technical missing: {technical_g:,}")


with q2:

    st.markdown("### D Acquisition")

    st.metric(
        "Completeness",
        f"{d_quality:.1f}%"
    )

    st.progress(d_quality / 100)

    st.write(f"Observed: {observed_d:,}")

    st.write(f"Not sampled: {not_sampled_d:,}")

    st.write(f"Technical missing: {technical_d:,}")


st.caption(
    "Completeness = Observed / (Observed + Technical missing). "
    "Not sampled entries are excluded from this calculation."
)


# =========================================================
# AUTOMATIC INSIGHTS
# =========================================================

section(
    "Research Insights",
    "Automatically generated observations."
)

insights = [

    f"The current selection contains "
    f"{total_records:,} metadata records.",

    f"The selected dataset includes "
    f"{sensor_count} sensor platform(s).",

    f"G observed entries: {observed_g:,}; "
    f"D observed entries: {observed_d:,}.",

    f"G technical missing entries: {technical_g:,}; "
    f"D technical missing entries: {technical_d:,}.",

    f"The current selection contains "
    f"{genotype_count} genotype(s) and "
    f"{dpi_count} DPI value(s)."

]

for item in insights:

    st.success(item)


# =========================================================
# ANALYSIS TABS
# =========================================================

section(
    "Analysis Workspace",
    "Explore the dataset using the following research modules."
)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([

    "📈 Collection Trends",

    "🧪 Treatment",

    "🌱 Genotypes",

    "🔥 DPI Heatmap",

    "🔍 Data Quality",

    "📋 Data Explorer",

    "Temporal Analysis"

])


# =========================================================
# TAB 1: COLLECTION TRENDS
# =========================================================

with tab1:

    st.subheader("Collection Trends by DPI")

    col1, col2 = st.columns(2)

    for col, value, title in [

        (col1, "G_count", "G Collection Count"),

        (col2, "D_count", "D Collection Count")

    ]:

        with col:

            plot_data = (

                filtered.groupby(
                    ["dpi", "sensor"],
                    dropna=False
                )[value]

                .sum(min_count=1)

                .reset_index()

                .dropna(
                    subset=["dpi", value]
                )

            )

            if plot_data.empty:

                st.info(
                    f"No {value} data available."
                )

            else:

                fig = px.line(

                    plot_data,

                    x="dpi",

                    y=value,

                    color="sensor",

                    markers=True,

                    text=value,

                    title=title

                )

                fig.update_traces(

                    mode="lines+markers+text",

                    texttemplate="%{text:.0f}",

                    textposition="top center",

                    marker=dict(size=8)

                )

                fig.update_xaxes(
                    title="Days Post Inoculation",
                    dtick=1
                )

                fig.update_yaxes(
                    title="Recorded Count"
                )

                st.plotly_chart(
                    chart_layout(fig),
                    use_container_width=True
                )


# =========================================================
# TAB 2: TREATMENT
# =========================================================

with tab2:

    st.subheader("Treatment Distribution")

    treatment_data = (

        filtered.groupby(
            ["sensor", "treatment"],
            dropna=False
        )

        .size()

        .reset_index(
            name="records"
        )

    )

    if not treatment_data.empty:

        fig = px.bar(

            treatment_data,

            x="sensor",

            y="records",

            color="treatment",

            barmode="group",

            text="records",

            title="Treatment Records by Sensor"

        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )


    st.subheader("Treatment Collection Trend")

    trend_data = (

        filtered.groupby(
            ["dpi", "treatment"],
            dropna=False
        )["G_count"]

        .sum(min_count=1)

        .reset_index()

        .dropna(
            subset=["dpi", "G_count"]
        )

    )

    if not trend_data.empty:

        fig = px.line(

            trend_data,

            x="dpi",

            y="G_count",

            color="treatment",

            markers=True,

            title="G Count by Treatment"

        )

        fig.update_xaxes(
            title="Days Post Inoculation",
            dtick=1
        )

        fig.update_yaxes(
            title="Recorded G Count"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )


# =========================================================
# TAB 3: GENOTYPES
# =========================================================

with tab3:

    st.subheader("Genotype Comparison")

    genotype_data = (

        filtered.groupby(
            ["genotype", "sensor"],
            dropna=False
        )[["G_count", "D_count"]]

        .sum(min_count=1)

        .reset_index()

    )

    col1, col2 = st.columns(2)

    for col, value, title in [

        (col1, "G_count", "G Count by Genotype"),

        (col2, "D_count", "D Count by Genotype")

    ]:

        with col:

            plot_data = genotype_data.dropna(
                subset=[value]
            )

            if plot_data.empty:

                st.info(
                    f"No {value} values available."
                )

            else:

                fig = px.bar(

                    plot_data,

                    x="genotype",

                    y=value,

                    color="sensor",

                    barmode="group",

                    text=value,

                    title=title

                )

                fig.update_traces(

                    texttemplate="%{text:.0f}",

                    textposition="outside",

                    cliponaxis=False

                )

                fig.update_xaxes(
                    title="Genotype",
                    tickangle=-25
                )

                fig.update_yaxes(
                    title="Recorded Count"
                )

                st.plotly_chart(
                    chart_layout(fig, 420),
                    use_container_width=True
                )


# =========================================================
# TAB 4: DPI HEATMAP
# =========================================================

with tab4:

    st.subheader("Genotype and DPI Heatmaps")

    col1, col2 = st.columns(2)

    for col, value, title in [

        (col1, "G_count", "G Count Heatmap"),

        (col2, "D_count", "D Count Heatmap")

    ]:

        with col:

            heatmap_data = filtered.pivot_table(

                index="genotype",

                columns="dpi",

                values=value,

                aggfunc="sum"

            )

            if heatmap_data.empty:

                st.info(
                    f"No {value} data available."
                )

            else:

                fig = go.Figure(

                    data=go.Heatmap(

                        z=heatmap_data.values,

                        x=[
                            str(x)
                            for x in heatmap_data.columns
                        ],

                        y=[
                            str(y)
                            for y in heatmap_data.index
                        ],

                        colorscale="Teal",

                        text=heatmap_data.values,

                        texttemplate="%{text:.0f}",

                        colorbar=dict(
                            title="Count"
                        )

                    )

                )

                fig.update_layout(
                    title=title,
                    xaxis_title="DPI",
                    yaxis_title="Genotype"
                )

                st.plotly_chart(
                    chart_layout(fig, 430),
                    use_container_width=True
                )


# =========================================================
# TAB 5: ADVANCED DATA QUALITY AUDIT
# =========================================================

with tab5:

    st.subheader("Advanced Data Quality Audit")

    st.caption(
        "Automated validation of the currently selected collection records."
    )

    quality_report = build_quality_report(filtered)

    total_checks = len(quality_report)

    passed_checks = int(
        quality_report["Status"].eq("PASS").sum()
    )

    failed_checks = total_checks - passed_checks

    q1, q2, q3 = st.columns(3)

    q1.metric(
        "Total Validation Checks",
        total_checks
    )

    q2.metric(
        "Passed Checks",
        passed_checks
    )

    q3.metric(
        "Warnings",
        failed_checks
    )

    st.divider()

    if failed_checks == 0:

        st.success(
            "All data quality validation checks passed!"
        )

    else:

        st.warning(
            f"{failed_checks} validation checks require attention."
        )

    st.subheader("Validation Results")

    st.dataframe(
        quality_report,
        use_container_width=True,
        hide_index=True
    )

    # Validation summary chart

    status_summary = (

        quality_report.groupby("Status")

        .size()

        .reset_index(name="Checks")

    )

    fig = px.bar(

        status_summary,

        x="Status",

        y="Checks",

        color="Status",

        text="Checks",

        title="Validation Check Summary"

    )

    fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        chart_layout(fig, 320),
        use_container_width=True
    )

    # Missing values

    st.subheader("Missing Values by Column")

    missing_report = pd.DataFrame({

        "Column": filtered.columns,

        "Missing Values": [

            int(filtered[column].isna().sum())

            for column in filtered.columns

        ]

    })

    missing_report = missing_report.sort_values(
        "Missing Values",
        ascending=False
    )

    st.dataframe(
        missing_report,
        use_container_width=True,
        hide_index=True
    )

    # Acquisition status

    st.subheader("Acquisition Status Analysis")

    for value, title in [

        ("G_status", "G Acquisition Status"),

        ("D_status", "D Acquisition Status")

    ]:

        status_data = (

            filtered.groupby(
                ["sensor", value],
                dropna=False
            )

            .size()

            .reset_index(
                name="records"
            )

        )

        if status_data.empty:

            st.info(
                f"No {value} data available."
            )

            continue

        fig = px.bar(

            status_data,

            x="sensor",

            y="records",

            color=value,

            barmode="stack",

            text="records",

            title=title

        )

        fig.update_traces(
            textposition="inside"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.info(
        "Empty cells indicate no HSI acquisition due to sampling. "
        "NA indicates missing data due to technical malfunction. "
        "These categories should not be interpreted as zero counts."
    )

    st.divider()

    st.download_button(

        label="⬇ Download Data Quality Report",

        data=quality_report.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="TerraSpectra_Data_Quality_Report.csv",

        mime="text/csv"

    )


# =========================================================
# TAB 6: DATA EXPLORER
# =========================================================

with tab6:

    st.subheader("Collection Metadata Explorer")

    display_data = filtered.drop(
        columns=["treatment_norm"],
        errors="ignore"
    )

    st.caption(
        f"{len(display_data):,} rows | "
        f"{len(display_data.columns)} columns"
    )

    st.dataframe(
        display_data,
        use_container_width=True,
        height=450,
        hide_index=True
    )

    csv_data = display_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="⬇ Download Filtered CSV",

        data=csv_data,

        file_name="TerraSpectra_Filtered_Data.csv",

        mime="text/csv"

    )


# =========================================================

# =========================================================
# TAB 7: TEMPORAL SAMPLING ANALYSIS
# =========================================================

with tab7:

    from src.temporal_analysis import analyze_temporal_sampling

    st.subheader("Temporal Sampling Consistency Analysis")

    try:
        temporal_detail, temporal_summary = analyze_temporal_sampling(filtered)

        col1, col2, col3 = st.columns(3)

        col1.metric("Sensor-Pot Groups", len(temporal_detail))
        col2.metric(
            "Average G Observation Rate",
            f"{temporal_detail['G_observation_rate'].mean():.1f}%"
        )
        col3.metric(
            "Average D Observation Rate",
            f"{temporal_detail['D_observation_rate'].mean():.1f}%"
        )

        st.markdown("### Sensor-wise Observation Comparison")

        chart_data = temporal_summary.set_index("sensor")[
            ["average_G_observation_rate", "average_D_observation_rate"]
        ]
        chart_data.columns = ["G Observation Rate (%)", "D Observation Rate (%)"]
        st.bar_chart(chart_data)

        st.markdown("### Maximum Observation Gap Comparison")

        gap_data = temporal_summary.set_index("sensor")[
            ["average_G_maximum_gap", "average_D_maximum_gap"]
        ]
        gap_data.columns = ["G Maximum Gap", "D Maximum Gap"]
        st.bar_chart(gap_data)

        threshold = st.number_input(
            "Flag maximum observation gaps at or above (DPI days)",
            min_value=1,
            max_value=100,
            value=4
        )

        flagged = temporal_detail[
            (
                temporal_detail["G_maximum_observation_gap"].fillna(0) >= threshold
            )
            |
            (
                temporal_detail["D_maximum_observation_gap"].fillna(0) >= threshold
            )
        ]

        st.metric("Groups above selected threshold", len(flagged))
        st.dataframe(flagged, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Temporal Detail CSV",
            temporal_detail.to_csv(index=False).encode("utf-8"),
            "TerraSpectra_Temporal_Detail.csv",
            "text/csv"
        )

        st.download_button(
            "Download Sensor Summary CSV",
            temporal_summary.to_csv(index=False).encode("utf-8"),
            "TerraSpectra_Temporal_Summary.csv",
            "text/csv"
        )

        st.info(
            "Observation gaps represent differences between consecutive "
            "recorded DPI values. They do not automatically indicate missed "
            "scheduled observations."
        )

    except (ValueError, KeyError) as error:
        st.error(f"Temporal analysis could not be generated: {error}")


# PDF REPORT GENERATION
# =========================================================

def generate_pdf():

    buffer = BytesIO()

    doc = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=40,

        leftMargin=40,

        topMargin=40,

        bottomMargin=40

    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(

        "ReportTitle",

        parent=styles["Title"],

        fontSize=21,

        textColor=colors.HexColor("#087F78"),

        spaceAfter=12

    )

    body_style = ParagraphStyle(

        "ReportBody",

        parent=styles["BodyText"],

        fontSize=9,

        leading=14

    )

    story = [

        Paragraph(
            "TerraSpectra Research Report",
            title_style
        ),

        Paragraph(
            "Hyperspectral Crop Collection Analytics",
            body_style
        ),

        Spacer(1, 12),

        Paragraph(
            "Generated: "
            + datetime.now().strftime(
                "%d %B %Y, %H:%M"
            ),
            body_style
        ),

        Spacer(1, 20),

        Paragraph(
            "Dataset Summary",
            styles["Heading2"]
        )

    ]

    rows = [

        ["Metric", "Value"],

        ["Collection Records", str(total_records)],

        ["Infected Records", str(infected)],

        ["Non-infected Records", str(non_infected)],

        ["Sensor Platforms", str(sensor_count)],

        ["Genotypes", str(genotype_count)],

        ["DPI Values", str(dpi_count)],

        ["G Observed", str(observed_g)],

        ["D Observed", str(observed_d)],

        ["G Completeness", f"{g_quality:.1f}%"],

        ["D Completeness", f"{d_quality:.1f}%"],

        ["Quality Checks Passed", str(passed_checks)],

        ["Quality Warnings", str(failed_checks)]

    ]

    table = Table(

        rows,

        colWidths=[320, 130],

        repeatRows=1

    )

    table.setStyle(

        TableStyle([

            (

                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#087F78")
            ),

            (

                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (

                "FONTNAME",
                (0, 0),
                (-1, 0),
                "Helvetica-Bold"
            ),

            (

                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#D0D7DE")
            ),

            (

                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#EDF5F5")
                ]
            ),

            (

                "PADDING",
                (0, 0),
                (-1, -1),
                8
            )

        ])

    )

    story.extend([

        table,

        Spacer(1, 20),

        Paragraph(
            "Data Quality Validation",
            styles["Heading2"]
        )

    ])

    quality_rows = [

        ["Validation Check", "Issues", "Status"]

    ]

    for _, row in quality_report.iterrows():

        quality_rows.append([

            str(row["Validation Check"]),

            str(row["Issues Found"]),

            str(row["Status"])

        ])

    quality_table = Table(

        quality_rows,

        colWidths=[260, 70, 100],

        repeatRows=1

    )

    quality_table.setStyle(

        TableStyle([

            (

                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#087F78")
            ),

            (

                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (

                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#D0D7DE")
            ),

            (

                "PADDING",
                (0, 0),
                (-1, -1),
                7
            )

        ])

    )

    story.extend([

        quality_table,

        Spacer(1, 20),

        Paragraph(
            "Research Limitations",
            styles["Heading2"]
        ),

        Paragraph(

            "This report analyses collection metadata "
            "and sampling patterns. The VNIR and SWIR "
            "files used in this project are collection-count "
            "metadata tables, not spectral image cubes or "
            "spectral-band measurements. No validated "
            "spectral disease prediction model is claimed. "
            "G and D are retained as source labels.",

            body_style

        )

    ])

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# EXPORT RESEARCH REPORT
# =========================================================

section(
    "Export Research Report",
    "Download a PDF snapshot of the active selection."
)

try:

    pdf_file = generate_pdf()

    st.download_button(

        label="📄 Download PDF Report",

        data=pdf_file,

        file_name="TerraSpectra_Research_Report.pdf",

        mime="application/pdf",

        type="primary"

    )

except Exception as error:

    st.error(
        f"PDF generation error: {error}"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "TerraSpectra | Hyperspectral Crop Research "
    "& Collection Analytics"
)

st.caption(
    "Research prototype • VNIR / SWIR • "
    "Collection metadata analytics"
)