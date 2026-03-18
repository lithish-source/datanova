"""
visualize.py
------------
VisualizationEngine class – generates and saves static Matplotlib/Seaborn
charts AND interactive Plotly charts for inclusion in reports and dashboards.

Usage
-----
    engine = VisualizationEngine(config, output_dir="outputs/graphs")
    paths  = engine.run(df, eda_results)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")           # headless rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

logger = logging.getLogger(__name__)


class VisualizationEngine:
    """Generates static and interactive visualizations."""

    def __init__(
        self,
        config: Dict[str, Any] | None = None,
        output_dir: str = "outputs/graphs",
    ) -> None:
        cfg = (config or {}).get("visualization", {})
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi: int      = cfg.get("figure_dpi", 150)
        self.palette: str  = cfg.get("palette", "viridis")
        self.interactive: bool = cfg.get("interactive", True)

        style = cfg.get("style", "seaborn-v0_8-darkgrid")
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use("ggplot")

        self._paths: List[str] = []
        logger.info("VisualizationEngine initialised → %s", self.output_dir)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        eda_results: Dict[str, Any] | None = None,
    ) -> List[str]:
        """
        Generate all charts and return a list of saved file paths.

        Parameters
        ----------
        df          : cleaned DataFrame
        eda_results : output from EDAAnalyzer.run()
        """
        self._paths.clear()
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        dt_cols      = df.select_dtypes(include="datetime").columns.tolist()

        # --- Static charts ---
        self._histograms(df, numeric_cols)
        self._boxplots(df, numeric_cols)
        self._correlation_heatmap(df, eda_results)
        if dt_cols:
            self._time_series(df, dt_cols[0], numeric_cols)
        self._pairplot(df, numeric_cols)
        self._categorical_bars(df)

        # --- Interactive Plotly charts ---
        if self.interactive:
            self._plotly_distribution(df, numeric_cols)
            if len(numeric_cols) >= 2:
                self._plotly_scatter_matrix(df, numeric_cols)
            if dt_cols:
                self._plotly_time_series(df, dt_cols[0], numeric_cols)

        logger.info("Generated %d charts.", len(self._paths))
        return list(self._paths)

    def _get_plottable_cat_cols(self, df: pd.DataFrame) -> List[str]:
        """Filter out high-cardinality categorical columns and uniform distributions to keep charts readable."""
        cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        valid = []
        n_rows = len(df)
        for c in cols:
            n_unique = df[c].nunique()
            if n_unique <= 1: continue
            if n_unique > 15: continue # Tighter threshold
            if n_rows > 10 and (n_unique / n_rows) > 0.4: continue
            
            # Skip perfectly uniform distributions (results in a useless flat bar chart)
            counts = df[c].value_counts()
            if counts.std() == 0 or (counts.max() == counts.min()):
                continue
                
            valid.append(c)
        return valid

    # ------------------------------------------------------------------
    # Static charts
    # ------------------------------------------------------------------
    def _save(self, fig: plt.Figure, name: str) -> str:
        path = str(self.output_dir / name)
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        self._paths.append(path)
        logger.debug("Saved static chart: %s", path)
        return path

    def _histograms(self, df: pd.DataFrame, cols: List[str]) -> None:
        cols = [c for c in cols if c != "is_outlier"][:12]
        if not cols:
            return
        ncols = 3
        nrows = (len(cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
        axes = np.array(axes).flatten()
        for i, col in enumerate(cols):
            axes[i].hist(
                df[col].dropna(), bins=30, color="#4f86c6", edgecolor="white", alpha=0.85
            )
            axes[i].set_title(col, fontsize=10, fontweight="bold")
            axes[i].set_xlabel("Value")
            axes[i].set_ylabel("Frequency")
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
        fig.tight_layout()
        self._save(fig, "histograms.png")

    def _boxplots(self, df: pd.DataFrame, cols: List[str]) -> None:
        cols = [c for c in cols if c != "is_outlier"][:12]
        if not cols:
            return
        ncols = 3
        nrows = (len(cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
        axes = np.array(axes).flatten()
        palette = sns.color_palette(self.palette, len(cols))
        for i, col in enumerate(cols):
            axes[i].boxplot(
                df[col].dropna(),
                patch_artist=True,
                boxprops=dict(facecolor=palette[i], alpha=0.7),
                medianprops=dict(color="red", linewidth=2),
            )
            axes[i].set_title(col, fontsize=10, fontweight="bold")
            axes[i].set_ylabel("Value")
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Boxplots – Outlier Detection", fontsize=14, fontweight="bold", y=1.01)
        fig.tight_layout()
        self._save(fig, "boxplots.png")

    def _correlation_heatmap(
        self,
        df: pd.DataFrame,
        eda_results: Dict[str, Any] | None,
    ) -> None:
        corr = (
            eda_results.get("correlation", pd.DataFrame())
            if eda_results
            else df.select_dtypes(include="number").corr()
        )
        if corr.empty:
            return
        # Limit to 15 most-varied columns for readability
        std_order = corr.std().sort_values(ascending=False).index[:15]
        corr = corr.loc[std_order, std_order]
        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            mask=mask,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
            linecolor="white",
            square=True,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
        fig.tight_layout()
        self._save(fig, "correlation_heatmap.png")

    def _time_series(
        self, df: pd.DataFrame, date_col: str, numeric_cols: List[str]
    ) -> None:
        cols = [c for c in numeric_cols if c != "is_outlier"][:4]
        if not cols:
            return
        ts = df[[date_col] + cols].copy().sort_values(date_col)
        fig, axes = plt.subplots(len(cols), 1, figsize=(14, 4 * len(cols)), sharex=True)
        if len(cols) == 1:
            axes = [axes]
        palette = sns.color_palette(self.palette, len(cols))
        for ax, col, color in zip(axes, cols, palette):
            ax.plot(ts[date_col], ts[col], linewidth=1.5, color=color, alpha=0.9)
            ax.fill_between(ts[date_col], ts[col], alpha=0.12, color=color)
            ax.set_ylabel(col, fontsize=9)
            ax.set_title(f"{col} over time", fontsize=10, fontweight="bold")
        axes[-1].set_xlabel(date_col)
        fig.suptitle("Time-Series Trends", fontsize=14, fontweight="bold", y=1.01)
        fig.tight_layout()
        self._save(fig, "time_series.png")

    def _pairplot(self, df: pd.DataFrame, numeric_cols: List[str]) -> None:
        cols = [c for c in numeric_cols if c != "is_outlier"][:5]
        if len(cols) < 2:
            return
        hue = None
        cat_cols = self._get_plottable_cat_cols(df)
        if cat_cols:
            hue = cat_cols[0]
        g = sns.pairplot(
            df[cols + ([hue] if hue else [])].dropna(),
            hue=hue,
            palette="Set2",
            diag_kind="kde",
            plot_kws={"alpha": 0.5, "s": 15},
        )
        g.figure.suptitle("Pairplot", y=1.02, fontsize=14, fontweight="bold")
        path = str(self.output_dir / "pairplot.png")
        g.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close("all")
        self._paths.append(path)
        logger.debug("Saved pairplot.")

    def _categorical_bars(self, df: pd.DataFrame) -> None:
        """Bar charts showing top categories for each categorical column."""
        cat_cols = self._get_plottable_cat_cols(df)[:6]
        if not cat_cols:
            return
        ncols = min(3, len(cat_cols))
        nrows = (len(cat_cols) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
        axes = np.array(axes).flatten()
        palette = sns.color_palette(self.palette, 10)
        for i, col in enumerate(cat_cols):
            vc = df[col].value_counts().head(10)
            axes[i].barh(vc.index.astype(str), vc.values, color=palette[:len(vc)])
            axes[i].set_title(col, fontsize=10, fontweight="bold")
            axes[i].set_xlabel("Count")
            axes[i].invert_yaxis()
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Category Distributions", fontsize=14, fontweight="bold", y=1.01)
        fig.tight_layout()
        self._save(fig, "categorical_bars.png")

    # ------------------------------------------------------------------
    # Interactive Plotly charts
    # ------------------------------------------------------------------
    def _save_plotly(self, fig: go.Figure, name: str) -> str:
        path = str(self.output_dir / name)
        fig.write_html(path, include_plotlyjs="cdn")
        self._paths.append(path)
        logger.debug("Saved interactive chart: %s", path)
        return path

    def _plotly_distribution(self, df: pd.DataFrame, cols: List[str]) -> None:
        cols = [c for c in cols if c != "is_outlier"][:6]
        if not cols:
            return
        fig = go.Figure()
        for col in cols:
            fig.add_trace(
                go.Histogram(
                    x=df[col].dropna(),
                    name=col,
                    opacity=0.75,
                    nbinsx=30,
                )
            )
        fig.update_layout(
            barmode="overlay",
            title="Interactive Feature Distributions",
            xaxis_title="Value",
            yaxis_title="Count",
            template="plotly_dark",
            legend_title="Feature",
        )
        self._save_plotly(fig, "interactive_distributions.html")

    def _plotly_scatter_matrix(self, df: pd.DataFrame, cols: List[str]) -> None:
        cols = [c for c in cols if c != "is_outlier"][:5]
        if len(cols) < 2:
            return
        cat_cols = self._get_plottable_cat_cols(df)
        color_col = cat_cols[0] if cat_cols else None
        fig = px.scatter_matrix(
            df[cols + ([color_col] if color_col else [])].dropna(),
            dimensions=cols,
            color=color_col,
            title="Scatter Matrix",
            template="plotly_dark",
        )
        fig.update_traces(marker=dict(size=3, opacity=0.6))
        self._save_plotly(fig, "interactive_scatter_matrix.html")

    def _plotly_time_series(
        self, df: pd.DataFrame, date_col: str, numeric_cols: List[str]
    ) -> None:
        cols = [c for c in numeric_cols if c != "is_outlier"][:4]
        if not cols:
            return
        ts = df[[date_col] + cols].sort_values(date_col)
        fig = go.Figure()
        for col in cols:
            fig.add_trace(
                go.Scatter(
                    x=ts[date_col],
                    y=ts[col],
                    mode="lines",
                    name=col,
                    line=dict(width=1.5),
                )
            )
        fig.update_layout(
            title="Interactive Time-Series",
            xaxis_title=date_col,
            yaxis_title="Value",
            template="plotly_dark",
            hovermode="x unified",
        )
        self._save_plotly(fig, "interactive_time_series.html")
