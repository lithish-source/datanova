"""
preprocess.py
-------------
Preprocessor class – cleans raw DataFrames by handling missing values,
removing duplicates, correcting types, detecting outliers, and
performing basic feature engineering.  Every step is logged.

Usage
-----
    preprocessor = Preprocessor(config)
    df_clean = preprocessor.run(df_raw)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class Preprocessor:
    """End-to-end data-cleaning and feature-engineering pipeline."""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        """
        Parameters
        ----------
        config : dict, optional
            ``preprocessing`` section of the global config.
        """
        cfg = (config or {}).get("preprocessing", {})
        self.handle_missing: bool = cfg.get("handle_missing", True)
        self.missing_strategy: str = cfg.get("missing_strategy", "median")
        self.remove_duplicates: bool = cfg.get("remove_duplicates", True)
        self.detect_outliers: bool = cfg.get("detect_outliers", True)
        self.outlier_method: str = cfg.get("outlier_method", "iqr")
        self.outlier_threshold: float = cfg.get("outlier_threshold", 1.5)
        self.feature_engineering: bool = cfg.get("feature_engineering", True)
        self.missing_drop_threshold: float = cfg.get("missing_drop_threshold", 0.8)

        self._log: List[str] = []
        logger.info("Preprocessor initialised (strategy=%s).", self.missing_strategy)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.

        Parameters
        ----------
        df : pd.DataFrame
            Raw input data.

        Returns
        -------
        pd.DataFrame
            Cleaned and enriched DataFrame.
        """
        self._log.clear()
        logger.info("Starting preprocessing on %d rows × %d cols.", *df.shape)
        df = df.copy()

        df = self._correct_types(df)
        if self.remove_duplicates:
            df = self._remove_duplicates(df)
        if self.handle_missing:
            df = self._handle_missing(df)
        if self.detect_outliers:
            df = self._detect_and_flag_outliers(df)
        if self.feature_engineering:
            df = self._engineer_features(df)

        logger.info(
            "Preprocessing complete – %d rows × %d cols remain.", *df.shape
        )
        return df

    @property
    def processing_log(self) -> List[str]:
        """Return the list of logged preprocessing steps."""
        return list(self._log)

    # ------------------------------------------------------------------
    # Private steps
    # ------------------------------------------------------------------
    def _correct_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Attempt to parse date-like columns and downcast numerics."""
        for col in df.columns:
            # Try date parsing
            if df[col].dtype == object:
                try:
                    converted = pd.to_datetime(df[col], format="mixed", dayfirst=False)
                    if converted.notna().sum() > len(df) * 0.5:
                        df[col] = converted
                        msg = f"Column '{col}' -> datetime"
                        self._log.append(msg)
                        logger.debug(msg)
                except (ValueError, TypeError):
                    pass
            # Downcast numeric
            if pd.api.types.is_numeric_dtype(df[col]):
                if pd.api.types.is_float_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], downcast="float")
                elif pd.api.types.is_integer_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], downcast="integer")
        self._log.append("Type correction complete.")
        logger.info("Type correction complete.")
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop duplicate rows."""
        n_before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        n_dropped = n_before - len(df)
        msg = f"Removed {n_dropped} duplicate rows."
        self._log.append(msg)
        logger.info(msg)
        return df

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute or drop missing values based on the configured strategy."""
        total_missing = int(df.isna().sum().sum())
        if total_missing == 0:
            self._log.append("No missing values found.")
            logger.info("No missing values found.")
            return df

        logger.info("Missing values detected: %d total.", total_missing)

        # Drop columns where missing % exceeds threshold
        missing_pct = df.isna().mean()
        cols_to_drop = missing_pct[missing_pct > self.missing_drop_threshold].index.tolist()
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            msg = f"Dropped {len(cols_to_drop)} columns with >{self.missing_drop_threshold*100:.0f}% missing: {cols_to_drop}"
            self._log.append(msg)
            logger.info(msg)

        for col in df.columns:
            n_miss = int(df[col].isna().sum())
            if n_miss == 0:
                continue

            if pd.api.types.is_numeric_dtype(df[col]):
                if self.missing_strategy == "mean":
                    fill = df[col].mean()
                elif self.missing_strategy == "median":
                    fill = df[col].median()
                elif self.missing_strategy == "mode":
                    fill = df[col].mode().iloc[0] if not df[col].mode().empty else 0
                elif self.missing_strategy == "drop":
                    df = df.dropna(subset=[col])
                    self._log.append(f"Dropped {n_miss} rows with NaN in '{col}'.")
                    continue
                else:
                    fill = df[col].median()

                df[col] = df[col].fillna(fill)
                msg = f"Imputed {n_miss} NaNs in '{col}' with {self.missing_strategy} ({fill:.4g})."
            else:
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "UNKNOWN"
                df[col] = df[col].fillna(mode_val)
                msg = f"Imputed {n_miss} NaNs in '{col}' with mode ('{mode_val}')."

            self._log.append(msg)
            logger.info(msg)

        return df.reset_index(drop=True)

    def _detect_and_flag_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag outliers using IQR or z-score and add an ``_outlier`` column."""
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        outlier_mask = pd.Series(False, index=df.index)

        for col in numeric_cols:
            if self.outlier_method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - self.outlier_threshold * iqr
                upper = q3 + self.outlier_threshold * iqr
                col_outliers = (df[col] < lower) | (df[col] > upper)
            else:  # z-score
                z = (df[col] - df[col].mean()) / df[col].std()
                col_outliers = z.abs() > self.outlier_threshold

            n_out = int(col_outliers.sum())
            if n_out > 0:
                msg = f"Detected {n_out} outliers in '{col}' ({self.outlier_method})."
                self._log.append(msg)
                logger.info(msg)
            outlier_mask = outlier_mask | col_outliers

        df["is_outlier"] = outlier_mask
        total = int(outlier_mask.sum())
        msg = f"Total rows flagged as outliers: {total}."
        self._log.append(msg)
        logger.info(msg)
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features from datetime and numeric columns."""
        # --- Datetime features ---
        datetime_cols = df.select_dtypes(include="datetime").columns.tolist()
        for col in datetime_cols:
            df[f"{col}_year"] = df[col].dt.year
            df[f"{col}_month"] = df[col].dt.month
            df[f"{col}_dayofweek"] = df[col].dt.dayofweek
            df[f"{col}_quarter"] = df[col].dt.quarter
            msg = f"Engineered year/month/dow/quarter from '{col}'."
            self._log.append(msg)
            logger.info(msg)

        # --- Ratio features (generic: any pair of numeric columns) ---
        numeric_cols = [
            c for c in df.select_dtypes(include="number").columns
            if c != "is_outlier" and not c.endswith(("_year", "_month", "_dayofweek", "_quarter"))
        ]
        ratios_created = 0
        if len(numeric_cols) >= 2:
            # Create ratio of first two numeric cols as a generic feature
            col_a, col_b = numeric_cols[0], numeric_cols[1]
            ratio_name = f"{col_a}_per_{col_b}"
            df[ratio_name] = np.where(
                df[col_b] > 0,
                df[col_a] / df[col_b],
                0,
            )
            ratios_created += 1
            msg = f"Engineered ratio '{ratio_name}'."
            self._log.append(msg)
            logger.info(msg)

        return df
