# DataNova — Automated Data Analytics Pipeline

> **A production-ready, end-to-end Python system for automated data acquisition, preprocessing, exploratory data analysis, visualization, and reporting.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents
- [Project Structure](#project-structure)
- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Running the Pipeline](#running-the-pipeline)
- [Streamlit Dashboard](#streamlit-dashboard)
- [Deployment](#deployment)
- [Architecture](#architecture)

---

## Project Structure

```
DataNova/
│
├── data/
│   ├── raw/                    ← Input datasets
│   └── processed/              ← Cleaned exports
│
├── outputs/
│   ├── graphs/                 ← PNG & HTML charts
│   └── reports/                ← HTML EDA report
│
├── logs/                       ← Pipeline run logs
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py          ← DataLoader class
│   ├── preprocess.py           ← Preprocessor class
│   ├── eda.py                  ← EDAAnalyzer class
│   ├── visualize.py            ← VisualizationEngine class
│   ├── report_generator.py     ← ReportGenerator class
│   └── publisher.py            ← PipelineController class
│
├── app.py                      ← Streamlit dashboard
├── main.py                     ← CLI entry-point
├── generate_sample_data.py     ← Sample dataset generator
├── config.yaml                 ← Global configuration
├── requirements.txt
└── README.md
```

---

## Features

| Feature | Details |
|---|---|
| **Data Sources** | CSV, Excel, JSON, SQLite, REST API, HTML scraping |
| **Preprocessing** | Missing values, duplicates, type correction, outlier detection (IQR / Z-score), feature engineering |
| **EDA** | Summary stats, correlation matrix, distribution analysis, normality test, trend detection |
| **Visualizations** | Histograms, boxplots, pairplot, heatmap, time-series (Matplotlib/Seaborn) + interactive Plotly charts |
| **Reports** | Self-contained dark-themed HTML report with tables, charts, and preprocessing log |
| **Dashboard** | Streamlit app with 5 tabs: Data, EDA, Visualizations, Report, Download |
| **Logging** | `logging` module to file + console with configurable level |

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/DataNova.git
cd DataNova
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python generate_sample_data.py
```

### 3. Run the Full Pipeline

```bash
python main.py
```

### 4. Launch the Dashboard

```bash
streamlit run app.py
```

---

## Configuration

All settings live in `config.yaml`:

```yaml
preprocessing:
  missing_strategy: median   # mean | median | mode | drop
  outlier_method:   iqr      # iqr | zscore
  outlier_threshold: 1.5

visualization:
  interactive: true          # generate Plotly HTML charts
  figure_dpi:  150

report:
  title: "Automated EDA Report"
```

---

## Running the Pipeline

```bash
# Default (uses config.yaml default file)
python main.py

# Custom input file
python main.py --input data/raw/my_data.xlsx

# Generate sample data first, then run
python main.py --generate-sample

# Custom config
python main.py --config my_config.yaml
```

---

## Streamlit Dashboard

```bash
streamlit run app.py
```

- Upload CSV / Excel / JSON
- View raw vs cleaned data
- Explore interactive EDA charts
- Download cleaned CSV and HTML report

---

## Deployment

### Local

```bash
pip install -r requirements.txt
streamlit run app.py
```

### GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/DataNova.git
git push -u origin main
```

### Streamlit Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app.
3. Select your repo and set **Main file path** to `app.py`.
4. Click **Deploy**.

> **Note:** The pipeline auto-generates its sample data on first run in Streamlit Cloud via the `--generate-sample` flag (or by importing `generate_sample_data` in your `app.py` if needed).

---

## Architecture

```
DataLoader ──► Preprocessor ──► EDAAnalyzer
                                     │
                              VisualizationEngine
                                     │
                              ReportGenerator
                                     │
                           PipelineController
                            (orchestrates all)
```

---

## License

MIT © 2026 — Built for DSA0423 Capstone Project
