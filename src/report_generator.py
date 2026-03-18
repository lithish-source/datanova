"""
report_generator.py
-------------------
ReportGenerator class – compiles EDA statistics and saved chart paths
into a styled, self-contained HTML report (and an optional Markdown
summary).

Usage
-----
    gen   = ReportGenerator(config, output_dir="outputs/reports")
    paths = gen.run(df, eda_results, chart_paths)
"""

from __future__ import annotations

import base64
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Jinja2 HTML template (embedded to keep the project self-contained)
# ---------------------------------------------------------------------------
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{{ title }}</title>
  <style>
    :root {
      --bg: #0f1117; --surface: #1a1d27; --accent: #4f86c6;
      --text: #e0e0e0; --muted: #8a8fa8; --success: #4caf82;
      --border: #2a2d3e;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: var(--bg); color: var(--text);
           font-family: 'Segoe UI', system-ui, sans-serif;
           line-height: 1.6; }
    header { background: linear-gradient(135deg,#1a1d27 0%,#0f1117 100%);
             border-bottom: 2px solid var(--accent);
             padding: 2rem 3rem; }
    header h1 { color: var(--accent); font-size: 2rem; letter-spacing: .5px; }
    header p  { color: var(--muted); margin-top: .4rem; }
    main { max-width: 1200px; margin: auto; padding: 2rem 2rem; }
    section { margin-bottom: 3rem; }
    h2 { color: var(--accent); border-bottom: 1px solid var(--border);
         padding-bottom: .5rem; margin-bottom: 1rem; font-size: 1.4rem; }
    h3 { color: var(--text); margin: 1rem 0 .5rem; font-size: 1rem; }
    /* stat cards */
    .stat-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(160px,1fr)); gap:1rem; }
    .stat-card { background: var(--surface); border: 1px solid var(--border);
                 border-radius: 10px; padding: 1rem; text-align: center; }
    .stat-card .value { font-size: 1.8rem; font-weight: 700; color: var(--accent); }
    .stat-card .label { font-size: .8rem; color: var(--muted); margin-top:.2rem; }
    /* tables */
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: .85rem; }
    thead { background: var(--surface); }
    th,td { padding: .55rem .8rem; border: 1px solid var(--border); text-align: right; }
    th { color: var(--accent); text-align: center; }
    td:first-child { text-align: left; color: var(--muted); }
    tr:nth-child(even) { background: rgba(255,255,255,.02); }
    /* images */
    .charts { display: grid; grid-template-columns: repeat(auto-fit,minmax(460px,1fr)); gap:1.5rem; }
    .chart-card { background: var(--surface); border-radius:10px;
                  border:1px solid var(--border); overflow:hidden; }
    .chart-card img { width:100%; display:block; }
    .chart-card .caption { padding:.6rem 1rem; color:var(--muted); font-size:.8rem; text-align:center; }
    /* preprocessing log */
    .log-list { background: var(--surface); border:1px solid var(--border);
                border-radius:10px; padding:1rem 1.5rem; }
    .log-list li { list-style:none; padding:.3rem 0;
                   border-bottom:1px solid var(--border); font-size:.85rem; }
    .log-list li:last-child { border-bottom: none; }
    footer { text-align:center; color:var(--muted); font-size:.8rem;
             padding: 2rem; border-top:1px solid var(--border); margin-top:2rem; }
  </style>
</head>
<body>
<header>
  <h1>{{ title }}</h1>
  <p>Generated on {{ timestamp }} &nbsp;|&nbsp; {{ total_rows }} rows &times; {{ total_cols }} columns</p>
</header>
<main>

<!-- ── Overview ──────────────────────────────────────────────── -->
<section>
  <h2>📊 Dataset Overview</h2>
  <div class="stat-grid">
    <div class="stat-card"><div class="value">{{ total_rows }}</div><div class="label">Total Rows</div></div>
    <div class="stat-card"><div class="value">{{ total_cols }}</div><div class="label">Columns</div></div>
    <div class="stat-card"><div class="value">{{ numeric_cols }}</div><div class="label">Numeric</div></div>
    <div class="stat-card"><div class="value">{{ cat_cols }}</div><div class="label">Categorical</div></div>
    <div class="stat-card"><div class="value">{{ total_missing }}</div><div class="label">Missing Values</div></div>
    <div class="stat-card"><div class="value">{{ outlier_count }}</div><div class="label">Outlier Rows</div></div>
  </div>
</section>

<!-- ── Summary Statistics ──────────────────────────────────── -->
<section>
  <h2>📋 Summary Statistics</h2>
  <div class="table-wrap">{{ summary_html }}</div>
</section>

<!-- ── Missing Values ──────────────────────────────────────── -->
{% if missing_html %}
<section>
  <h2>⚠️ Missing Value Report</h2>
  <div class="table-wrap">{{ missing_html }}</div>
</section>
{% endif %}

<!-- ── Top Correlations ────────────────────────────────────── -->
{% if top_corr_html %}
<section>
  <h2>🔗 Top Feature Correlations</h2>
  <div class="table-wrap">{{ top_corr_html }}</div>
</section>
{% endif %}

<!-- ── Distribution Analysis ──────────────────────────────── -->
{% if dist_rows %}
<section>
  <h2>📈 Distribution Analysis</h2>
  <div class="table-wrap">
  <table>
    <thead><tr><th>Feature</th><th>Mean</th><th>Median</th><th>Std</th><th>Skewness</th><th>Kurtosis</th><th>Normal (p≥0.05)</th></tr></thead>
    <tbody>
    {% for row in dist_rows %}
    <tr>
      <td>{{ row.feature }}</td>
      <td>{{ row.mean }}</td>
      <td>{{ row.median }}</td>
      <td>{{ row.std }}</td>
      <td>{{ row.skewness }}</td>
      <td>{{ row.kurtosis }}</td>
      <td>{{ row.is_normal_p05 }}</td>
    </tr>
    {% endfor %}
    </tbody>
  </table>
  </div>
</section>
{% endif %}

<!-- ── Preprocessing Log ───────────────────────────────────── -->
{% if preprocess_log %}
<section>
  <h2>🔧 Preprocessing Log</h2>
  <ul class="log-list">
    {% for entry in preprocess_log %}<li>✔ {{ entry }}</li>{% endfor %}
  </ul>
</section>
{% endif %}

<!-- ── Visualizations ─────────────────────────────────────── -->
{% if chart_images %}
<section>
  <h2>🖼️ Visualizations</h2>
  <div class="charts">
    {% for img in chart_images %}
    <div class="chart-card">
      <img src="{{ img.src }}" alt="{{ img.name }}">
      <div class="caption">{{ img.name }}</div>
    </div>
    {% endfor %}
  </div>
</section>
{% endif %}

<!-- ── Trend Analysis ────────────────────────────────────────── -->
{% if trend_rows %}
<section>
  <h2>📉 Trend Analysis</h2>
  <div class="table-wrap">
  <table>
    <thead><tr><th>Feature</th><th>Slope</th><th>R²</th><th>p-value</th><th>Trending</th></tr></thead>
    <tbody>
    {% for row in trend_rows %}
    <tr>
      <td>{{ row.feature }}</td>
      <td>{{ row.slope }}</td>
      <td>{{ row.r_squared }}</td>
      <td>{{ row.p_value }}</td>
      <td>{{ row.trending }}</td>
    </tr>
    {% endfor %}
    </tbody>
  </table>
  </div>
</section>
{% endif %}

<!-- ── Categorical Analysis ──────────────────────────────────── -->
{% if cat_rows %}
<section>
  <h2>🏷️ Categorical Summary</h2>
  <div class="table-wrap">
  <table>
    <thead><tr><th>Column</th><th>Unique Values</th><th>Top Value</th><th>Top Frequency</th></tr></thead>
    <tbody>
    {% for row in cat_rows %}
    <tr>
      <td>{{ row.column }}</td>
      <td>{{ row.unique }}</td>
      <td>{{ row.top_value }}</td>
      <td>{{ row.top_freq }}</td>
    </tr>
    {% endfor %}
    </tbody>
  </table>
  </div>
</section>
{% endif %}

</main>
<footer>
  Auto-generated by <strong>DataNova Pipeline</strong> &nbsp;|&nbsp; {{ timestamp }}
</footer>
</body>
</html>
"""


class ReportGenerator:
    """Compiles EDA results and chart files into an HTML report."""

    def __init__(
        self,
        config: Dict[str, Any] | None = None,
        output_dir: str = "outputs/reports",
    ) -> None:
        cfg = (config or {}).get("report", {})
        self.title:    str  = cfg.get("title", "Automated EDA Report")
        self.output_dir     = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("ReportGenerator initialised → %s", self.output_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        eda_results: Dict[str, Any],
        chart_paths: List[str],
        preprocess_log: List[str] | None = None,
    ) -> str:
        """
        Build the HTML report and return its file path.
        """
        try:
            from jinja2 import Environment
        except ImportError:
            raise ImportError("Install jinja2: pip install jinja2")

        timestamp    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        summary_df   = eda_results.get("summary", pd.DataFrame())
        missing_df   = eda_results.get("missing_report", pd.DataFrame())
        top_corr_df  = eda_results.get("top_correlations", pd.DataFrame())
        dist_data    = eda_results.get("distribution", {})

        # --- Stat cards ---
        total_rows   = len(df)
        total_cols   = df.shape[1]
        numeric_cols = df.select_dtypes(include="number").shape[1]
        cat_cols     = df.select_dtypes(include="object").shape[1]
        total_miss   = int(df.isna().sum().sum())
        outlier_cnt  = int(df["is_outlier"].sum()) if "is_outlier" in df.columns else "N/A"

        # --- Table HTML helpers ---
        tbl_attrs = 'border="1" class="dataframe"'
        summary_html  = summary_df.round(4).to_html(classes="dataframe") if not summary_df.empty else ""
        missing_html  = missing_df.to_html(classes="dataframe") if not missing_df.empty else ""
        top_corr_html = (
            top_corr_df.round(4).to_html(index=False, classes="dataframe")
            if not top_corr_df.empty
            else ""
        )

        # --- Distribution rows ---
        dist_rows = [
            dict(
                feature=col,
                mean=f"{v['mean']:.4g}",
                median=f"{v['median']:.4g}",
                std=f"{v['std']:.4g}",
                skewness=f"{v['skewness']:.4g}",
                kurtosis=f"{v['kurtosis']:.4g}",
                is_normal_p05="✅" if v["is_normal_p05"] else "❌",
            )
            for col, v in dist_data.items()
        ]

        # --- Chart images (PNG only, embed as base64 for portability) ---
        chart_images = []
        for p in chart_paths:
            if not p.endswith(".png"):
                continue
            try:
                with open(p, "rb") as img_f:
                    b64 = base64.b64encode(img_f.read()).decode("utf-8")
                chart_images.append({
                    "src": f"data:image/png;base64,{b64}",
                    "name": Path(p).stem.replace("_", " ").title(),
                })
            except FileNotFoundError:
                logger.warning("Chart file not found (skipped): %s", p)
                continue

        # --- Trend rows ---
        trend_data = eda_results.get("trends", {})
        trend_rows = [
            dict(
                feature=col,
                slope=f"{v['slope']:.6g}",
                r_squared=f"{v['r_squared']:.4f}",
                p_value=f"{v['p_value']:.6f}",
                trending="Yes" if v["trending"] else "No",
            )
            for col, v in trend_data.items()
        ]

        # --- Categorical rows ---
        cat_data = eda_results.get("categorical", {})
        cat_rows = [
            dict(
                column=col,
                unique=v["unique_count"],
                top_value=v["top_value"],
                top_freq=v["top_freq"],
            )
            for col, v in cat_data.items()
        ]

        env = Environment()
        template = env.from_string(_HTML_TEMPLATE)
        html = template.render(
            title=self.title,
            timestamp=timestamp,
            total_rows=total_rows,
            total_cols=total_cols,
            numeric_cols=numeric_cols,
            cat_cols=cat_cols,
            total_missing=total_miss,
            outlier_count=outlier_cnt,
            summary_html=summary_html,
            missing_html=missing_html,
            top_corr_html=top_corr_html,
            dist_rows=dist_rows,
            trend_rows=trend_rows,
            cat_rows=cat_rows,
            preprocess_log=preprocess_log or [],
            chart_images=chart_images,
        )

        report_path = str(self.output_dir / "eda_report.html")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)

        logger.info("HTML report saved → %s", report_path)
        return report_path
