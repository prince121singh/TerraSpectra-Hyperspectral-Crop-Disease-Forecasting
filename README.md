# 🌾 TerraSpectra
### Hyperspectral Crop Disease Research & Collection Analytics

TerraSpectra is a data science project focused on analysing wheat leaf collection records associated with Visible-Near Infrared (VNIR) and Short-Wave Infrared (SWIR) hyperspectral imaging.

The project explores collection patterns across sampling dates, wheat genotypes, and infection treatments through data preprocessing, exploratory data analysis, visualization, and an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyse wheat leaf collection records.
- Explore VNIR and SWIR sampling patterns.
- Compare infected and non-infected treatment groups.
- Study genotype-wise collection distributions.
- Identify missing and technically unavailable observations.
- Present analytical findings through an interactive dashboard.

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Scikit-learn

## 📁 Project Structure

```text
TerraSpectra/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   ├── Data_description.csv
│   │   ├── VNIR_data.csv
│   │   └── SWIR_data.csv
│   │
│   └── processed/
│       ├── leaf_annotations_clean.csv
│       ├── high_confidence_annotations.csv
│       └── collection_analysis.csv
│
├── notebooks/
├── src/
│   ├── preprocessing.py
│   ├── eda.py
│   ├── analyze_collection.py
│   └── visualization.py
│
├── models/
├── reports/
│   ├── figures/
│   └── eda_summary.csv
│
├── docs/
├── requirements.txt
└── README.md
```

## 📊 Dataset Overview

The project uses wheat Septoria disease dataset records containing:

- Wheat genotype information.
- Infection treatment labels.
- Pot identification.
- Sampling dates in days post inoculation.
- VNIR collection records.
- SWIR collection records.
- Leaf annotation and confidence information.

## 📈 Current Processing Results

| Metric | Result |
|---|---:|
| Total collection records | 1,728 |
| VNIR records | 864 |
| SWIR records | 864 |
| Infected records | 864 |
| Non-infected records | 864 |
| EPO_67 records | 864 |
| EPO_68 records | 864 |
| Duplicate records | 0 |

## 📉 Visual Analytics

The project generates visualizations for:

1. VNIR and SWIR collection trends.
2. G and D measurement counts across sampling dates.
3. Infected versus non-infected groups.
4. Wheat genotype comparison.
5. Missing-data distribution.
6. Treatment distribution.

## 🚀 Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate into the project:

```bash
cd TerraSpectra
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

Preprocess annotation data:

```bash
python src/preprocessing.py
```

Run exploratory analysis:

```bash
python src/eda.py
```

Run collection analysis:

```bash
python src/analyze_collection.py
```

Generate visualizations:

```bash
python src/visualization.py
```

Launch the interactive dashboard:

```bash
streamlit run app/streamlit_app.py
```

## 📊 Dashboard Features

- Interactive KPI cards.
- Sensor-wise analysis.
- Treatment comparison.
- Genotype analysis.
- Date-wise collection trends.
- Missing-data analysis.
- Dataset filtering and CSV export.

## ⚠️ Research Scope and Limitations

The current implementation focuses on collection metadata, leaf annotations, and sampling-pattern analysis.

The available CSV files do not contain the underlying hyperspectral image cubes or complete spectral measurements.

Therefore, this version does not claim to perform validated spectral disease classification or disease forecasting.

Further model development requires the corresponding hyperspectral measurements and appropriate validation.

## 🔬 Future Scope

- Integration of original VNIR and SWIR hyperspectral image cubes.
- Spectral preprocessing and feature extraction.
- Spectral disease classification.
- Machine learning model evaluation.
- Disease progression analysis.
- Advanced interactive research dashboard.

## 👨‍💻 Project Information

**Project:** TerraSpectra  
**Domain:** Data Science and Machine Learning  
**Application Area:** Agricultural Research  
**Focus:** Wheat Septoria Disease and Hyperspectral Imaging

---

*TerraSpectra — Exploring agricultural data through intelligent analytics.*