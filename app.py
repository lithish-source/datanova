"""
app.py
------
Streamlit dashboard for the DataNova pipeline.

Run locally:
    streamlit run app.py

Features
--------
• Upload any CSV / Excel file
• View raw and cleaned dataset side-by-side
• Automated EDA statistics
• Interactive Plotly visualisations
• Download cleaned CSV and HTML report
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataNova · Analytics Pipeline",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark premium look) ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.hero { background: linear-gradient(135deg, #1a1d27 0%, #0f1117 100%);
        border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem;
        border: 1px solid #2a2d3e; }
.hero h1 { color: #4f86c6; font-size: 2.2rem; font-weight: 700; margin: 0; }
.hero p  { color: #8a8fa8; margin: .4rem 0 0; font-size: 1rem; }
.kpi-card { background: #1a1d27; border-radius: 12px; padding: 1rem 1.5rem;
            border: 1px solid #2a2d3e; text-align: center; }
.kpi-val  { font-size: 2rem; font-weight: 700; color: #4f86c6; }
.kpi-lbl  { color: #8a8fa8; font-size: .8rem; margin-top: .2rem; }
div[data-testid="stSidebar"] { background: #1a1d27; }
.step-badge { display:inline-block; background:#4f86c6; color:#fff;
              border-radius:6px; padding:.15rem .5rem; font-size:.75rem;
              font-weight:600; margin-right:.5rem; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


@st.cache_data(show_spinner=False)
def run_pipeline_cached(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Run the full pipeline on uploaded bytes; cache by content hash."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from src.data_loader import DataLoader
    from src.preprocess import Preprocessor
    from src.eda import EDAAnalyzer
    from src.visualize import VisualizationEngine
    from src.report_generator import ReportGenerator

    # Persist to temp dir
    suffix = Path(filename).suffix
    tmp = tempfile.mkdtemp()
    input_path = os.path.join(tmp, filename)
    with open(input_path, "wb") as f:
        f.write(file_bytes)

    cfg = load_config()

    graphs_dir  = os.path.join(tmp, "graphs")
    reports_dir = os.path.join(tmp, "reports")
    os.makedirs(graphs_dir,  exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    loader      = DataLoader(cfg)
    preprocessor = Preprocessor(cfg)
    eda_engine  = EDAAnalyzer(cfg)
    visualizer  = VisualizationEngine(cfg, output_dir=graphs_dir)
    reporter    = ReportGenerator(cfg, output_dir=reports_dir)

    raw_df      = loader.load(input_path)
    clean_df    = preprocessor.run(raw_df)
    eda_results = eda_engine.run(clean_df)
    chart_paths = visualizer.run(clean_df, eda_results)
    report_path = reporter.run(
        clean_df, eda_results, chart_paths,
        preprocess_log=preprocessor.processing_log,
    )

    return {
        "raw_df":      raw_df,
        "clean_df":    clean_df,
        "eda_results": eda_results,
        "chart_paths": chart_paths,
        "report_path": report_path,
        "preprocess_log": preprocessor.processing_log,
    }


def kpi_row(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (val, label) in zip(cols, metrics):
        col.markdown(
            f'<div class="kpi-card"><div class="kpi-val">{val}</div>'
            f'<div class="kpi-lbl">{label}</div></div>',
            unsafe_allow_html=True,
        )


# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 DataNova Pipeline")
    st.markdown("---")
    uploaded = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls", "json"],
        help="CSV, Excel, or JSON file",
    )
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "An automated EDA pipeline built for capstone-level data engineering. "
        "Upload any tabular dataset to get instant insights, charts, and a report."
    )
    st.markdown("---")
    st.caption("DataNova · v1.0.0")


# ── Hero header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🔬 DataNova Analytics Pipeline</h1>
  <p>Automated data exploration, cleaning, analysis, and reporting in one click.</p>
</div>
""", unsafe_allow_html=True)


# ── Main content ─────────────────────────────────────────────────────────────────
if uploaded is None:
    st.info("👈  Upload a dataset using the sidebar to get started.")
    st.markdown("### What this does")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**📥 Load & Clean**\n\nAuto-detect format, handle missing values, remove duplicates, detect outliers.")
    c2.markdown("**📊 Analyse**\n\nSummary stats, correlations, distributions, trends — fully automated.")
    c3.markdown("**📤 Export**\n\nDownload cleaned CSV, interactive plots, and a full HTML report.")
    st.stop()

# ── Run pipeline ──────────────────────────────────────────────────────────────────
with st.spinner("⚙️  Running pipeline — this may take a moment …"):
    results = run_pipeline_cached(uploaded.getvalue(), uploaded.name)

raw_df    = results["raw_df"]
clean_df  = results["clean_df"]
eda       = results["eda_results"]
chart_paths = results["chart_paths"]
report_path = results["report_path"]
prep_log    = results["preprocess_log"]

# ── KPI row ───────────────────────────────────────────────────────────────────────
st.markdown("### 📈 Overview")
kpi_row([
    (f"{len(raw_df):,}",  "Raw Rows"),
    (f"{len(clean_df):,}", "Cleaned Rows"),
    (f"{clean_df.shape[1]}", "Columns"),
    (f"{int(raw_df.isna().sum().sum())}", "Missing Values"),
    (f"{int(clean_df.get('is_outlier', pd.Series(0)).sum())}", "Outliers Flagged"),
    (f"{len(chart_paths)}", "Charts Generated"),
])
st.markdown("")

# ── Tabs ──────────────────────────────────────────────────────────────────────────
tab_data, tab_eda, tab_viz, tab_report, tab_download = st.tabs([
    "🗃️ Data",
    "📊 EDA",
    "🖼️ Visualizations",
    "📄 Report",
    "⬇️ Download",
])

# ── Tab: Data ─────────────────────────────────────────────────────────────────────
with tab_data:
    col_raw, col_clean = st.columns(2)
    with col_raw:
        st.markdown("#### Raw Dataset")
        st.dataframe(raw_df.head(200), use_container_width=True, height=350)
    with col_clean:
        st.markdown("#### Cleaned Dataset")
        st.dataframe(clean_df.head(200), use_container_width=True, height=350)

    st.markdown("#### Preprocessing Log")
    for entry in prep_log:
        st.markdown(f"<span class='step-badge'>✔</span>{entry}", unsafe_allow_html=True)

# ── Tab: EDA ──────────────────────────────────────────────────────────────────────
with tab_eda:
    summary_df = eda.get("summary", pd.DataFrame())
    missing_df = eda.get("missing_report", pd.DataFrame())
    top_corr   = eda.get("top_correlations", pd.DataFrame())
    dist       = eda.get("distribution", {})

    st.markdown("#### Summary Statistics")
    if not summary_df.empty:
        st.dataframe(summary_df.round(4), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Missing Values")
        if not missing_df.empty:
            fig = px.bar(
                missing_df.reset_index().rename(columns={"index": "column"}),
                x="column", y="missing_pct",
                title="Missing % per Column",
                template="plotly_dark",
                color="missing_pct",
                color_continuous_scale="reds",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("No missing values!")

    with col_b:
        st.markdown("#### Top Correlations")
        if not top_corr.empty:
            fig = px.bar(
                top_corr,
                x="abs_corr",
                y=top_corr["feature_1"] + " ↔ " + top_corr["feature_2"],
                orientation="h",
                title="Strongest Feature Pairs",
                template="plotly_dark",
                color="abs_corr",
                color_continuous_scale="blues",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Distribution Analysis")
    if dist:
        dist_df = pd.DataFrame(dist).T.reset_index().rename(columns={"index": "feature"})
        st.dataframe(dist_df.round(4), use_container_width=True)

    corr_mtx = eda.get("correlation", pd.DataFrame())
    if not corr_mtx.empty:
        st.markdown("#### Correlation Heatmap")
        fig = px.imshow(
            corr_mtx,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            title="Correlation Matrix",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Tab: Visualizations ────────────────────────────────────────────────────────────
with tab_viz:
    png_paths  = [p for p in chart_paths if p.endswith(".png")]
    html_paths = [p for p in chart_paths if p.endswith(".html")]

    if png_paths:
        st.markdown("#### Static Charts")
        cols = st.columns(2)
        for i, img_path in enumerate(png_paths):
            cols[i % 2].image(img_path, use_container_width=True, caption=Path(img_path).stem.replace("_", " ").title())

    if html_paths:
        st.markdown("#### Interactive Charts")
        selected = st.selectbox(
            "Select interactive chart",
            options=html_paths,
            format_func=lambda p: Path(p).stem.replace("_", " ").title(),
        )
        with open(selected, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=520, scrolling=True)

    # Inline numeric distribution viewer
    st.markdown("#### Custom Distribution Explorer")
    numeric_cols = clean_df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        chosen = st.selectbox("Choose column", numeric_cols)
        fig = px.histogram(
            clean_df, x=chosen, nbins=40,
            marginal="box",
            title=f"Distribution of {chosen}",
            template="plotly_dark",
            color_discrete_sequence=["#4f86c6"],
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Tab: Report ───────────────────────────────────────────────────────────────────
with tab_report:
    if os.path.isfile(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report_html = f.read()
        st.components.v1.html(report_html, height=800, scrolling=True)
    else:
        st.error("Report not found.")

# ── Tab: Download ─────────────────────────────────────────────────────────────────
with tab_download:
    st.markdown("### Download Outputs")
    col1, col2 = st.columns(2)

    with col1:
        csv_buf = io.StringIO()
        clean_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="⬇️ Download Cleaned CSV",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        if os.path.isfile(report_path):
            with open(report_path, "rb") as f:
                st.download_button(
                    label="⬇️ Download HTML Report",
                    data=f.read(),
                    file_name="eda_report.html",
                    mime="text/html",
                    use_container_width=True,
                )
