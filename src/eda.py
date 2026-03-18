"""
eda.py
------
EDAAnalyzer class – computes automated exploratory analysis:
  • Summary statistics
  • Correlation matrix
  • Distribution parameters
  • Missing-value report
  • Trend detection on datetime-indexed series

Usage
-----
    analyzer = EDAAnalyzer(config)
    results  = analyzer.run(df)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


class EDAAnalyzer:
    """Automated Exploratory Data Analysis engine."""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        cfg = (config or {}).get("eda", {})
        self.correlation_method: str = cfg.get("correlation_method", "pearson")
        self.top_n: int = cfg.get("top_n_features", 10)
        self.bins: int = cfg.get("distribution_bins", 30)
        self.results: Dict[str, Any] = {}
        logger.info("EDAAnalyzer initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Execute all EDA steps on *df* and return a results dictionary.

        Keys returned
        -------------
        summary         – pd.DataFrame with descriptive statistics
        dtypes          – pd.Series of column dtypes
        missing_report  – pd.DataFrame with missing-value counts & %
        correlation     – pd.DataFrame (numeric correlation matrix)
        distribution    – dict[col, dict] with mean/std/skew/kurtosis
        trends          – dict[col, dict] with time-series trend stats
        top_correlations– pd.DataFrame of the strongest pair correlations
        """
        logger.info("Running EDA on %d rows × %d cols.", *df.shape)
        self.results = {
            "summary":          self._summary_statistics(df),
            "dtypes":           df.dtypes,
            "missing_report":   self._missing_report(df),
            "correlation":      self._correlation(df),
            "distribution":     self._distribution(df),
            "trends":           self._trend_detection(df),
            "top_correlations": self._top_correlations(df),
            "categorical":      self._categorical_analysis(df),
        }
        logger.info("EDA complete.")
        return self.results

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------
    def _summary_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        desc = df.describe(include="all").T
        desc["nunique"] = df.nunique()
        desc["dtype"]   = df.dtypes.astype(str)
        logger.debug("Summary statistics computed.")
        return desc

    def _missing_report(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = df.isna().sum()
        pct     = (missing / len(df) * 100).round(2)
        report  = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
        report  = report[report["missing_count"] > 0].sort_values(
            "missing_count", ascending=False
        )
        logger.debug("Missing-value report: %d columns with NaN.", len(report))
        return report

    def _correlation(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric = df.select_dtypes(include="number")
        if numeric.shape[1] < 2:
            return pd.DataFrame()
        corr = numeric.corr(method=self.correlation_method)
        logger.debug("Correlation matrix (%s) computed.", self.correlation_method)
        return corr

    def _top_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        corr = self._correlation(df)
        if corr.empty:
            return pd.DataFrame()
        # Extract upper triangle
        mask  = np.triu(np.ones(corr.shape), k=1).astype(bool)
        upper = corr.where(mask).stack().reset_index()
        upper.columns = ["feature_1", "feature_2", "correlation"]
        upper["abs_corr"] = upper["correlation"].abs()
        return upper.sort_values("abs_corr", ascending=False).head(self.top_n)

    def _distribution(self, df: pd.DataFrame) -> Dict[str, Dict]:
        numeric = df.select_dtypes(include="number")
        dist: Dict[str, Dict] = {}
        for col in numeric.columns:
            series = numeric[col].dropna()
            if len(series) < 3:
                continue
            skew   = float(series.skew())
            kurt   = float(series.kurtosis())
            # normaltest requires at least 8 samples
            try:
                _, pval = scipy_stats.normaltest(series)
                is_normal = bool(pval > 0.05)
            except Exception:
                is_normal = None  # insufficient data for test
            dist[col] = {
                "mean":          float(series.mean()),
                "median":        float(series.median()),
                "std":           float(series.std()),
                "skewness":      round(skew, 4),
                "kurtosis":      round(kurt, 4),
                "is_normal_p05": is_normal,
            }
        logger.debug("Distribution analysis for %d columns.", len(dist))
        return dist

    def _trend_detection(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Detect linear trends on numeric columns over any datetime index."""
        dt_cols = df.select_dtypes(include="datetime").columns.tolist()
        if not dt_cols:
            return {}

        trends: Dict[str, Dict] = {}
        date_col = dt_cols[0]
        numeric  = df.select_dtypes(include="number").columns.tolist()

        # Build a numeric time axis (days from start)
        t = (df[date_col] - df[date_col].min()).dt.days.values

        for col in numeric:
            y = df[col].dropna()
            t_aligned = t[y.index]
            if len(t_aligned) < 5:
                continue
            slope, intercept, r, p, _ = scipy_stats.linregress(t_aligned, y.values)
            trends[col] = {
                "slope":     round(float(slope), 6),
                "intercept": round(float(intercept), 4),
                "r_squared": round(float(r ** 2), 4),
                "p_value":   round(float(p), 6),
                "trending":  bool(p < 0.05),
            }

        logger.debug("Trend detection done for %d columns.", len(trends))
        return trends

    def _categorical_analysis(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Compute value counts and unique counts for categorical columns."""
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        result: Dict[str, Dict] = {}
        for col in cat_cols:
            vc = df[col].value_counts()
            result[col] = {
                "unique_count": int(df[col].nunique()),
                "top_value":    str(vc.index[0]) if len(vc) > 0 else None,
                "top_freq":     int(vc.iloc[0]) if len(vc) > 0 else 0,
                "top_5":        vc.head(5).to_dict(),
            }
        logger.debug("Categorical analysis for %d columns.", len(result))
        return result
