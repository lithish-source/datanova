"""
publisher.py
------------
PipelineController class – orchestrates the full end-to-end pipeline:
  DataLoader → Preprocessor → EDAAnalyzer → VisualizationEngine
             → ReportGenerator → file exports

Usage
-----
    ctrl = PipelineController.from_config_file("config.yaml")
    ctrl.run("data/raw/sample_sales.csv")
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

from src.data_loader import DataLoader
from src.eda import EDAAnalyzer
from src.preprocess import Preprocessor
from src.report_generator import ReportGenerator
from src.visualize import VisualizationEngine

logger = logging.getLogger(__name__)


class PipelineController:
    """Orchestrates the full data-pipeline workflow."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        paths = config.get("paths", {})
        self.raw_dir       = paths.get("raw_data",       "data/raw")
        self.processed_dir = paths.get("processed_data", "data/processed")
        self.graphs_dir    = paths.get("graphs",          "outputs/graphs")
        self.reports_dir   = paths.get("reports",         "outputs/reports")
        self.logs_dir      = paths.get("logs",             "logs")

        # Ensure all directories exist
        for d in [self.raw_dir, self.processed_dir,
                  self.graphs_dir, self.reports_dir, self.logs_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)

        self.loader      = DataLoader(config)
        self.preprocessor = Preprocessor(config)
        self.eda         = EDAAnalyzer(config)
        self.visualizer  = VisualizationEngine(config, output_dir=self.graphs_dir)
        self.reporter    = ReportGenerator(config,    output_dir=self.reports_dir)

    # ------------------------------------------------------------------
    @classmethod
    def from_config_file(cls, path: str = "config.yaml") -> "PipelineController":
        """Instantiate from a YAML config file."""
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded config from '%s'.", path)
        return cls(config)

    # ------------------------------------------------------------------
    def run(
        self,
        input_path: str | None = None,
        *,
        export_csv: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the full pipeline.

        Parameters
        ----------
        input_path : str, optional
            Path to the input data file.  Falls back to
            ``config.data_source.default_file`` if omitted.
        export_csv : bool
            Whether to save the cleaned DataFrame to ``data/processed/``.

        Returns
        -------
        dict with keys:
            raw_df, clean_df, eda_results, chart_paths, report_path
        """
        src = input_path or self.config.get("data_source", {}).get(
            "default_file", "data/raw/sample_sales.csv"
        )
        logger.info("=" * 60)
        logger.info("Pipeline START  <-  %s", src)
        logger.info("=" * 60)
        t_start = time.time()

        # 1. Load
        logger.info("[1/5] Loading data …")
        raw_df = self.loader.load(src)

        # 2. Preprocess
        logger.info("[2/5] Preprocessing …")
        clean_df = self.preprocessor.run(raw_df)

        # 3. EDA
        logger.info("[3/5] Running EDA …")
        eda_results = self.eda.run(clean_df)

        # 4. Visualize
        logger.info("[4/5] Generating visualizations …")
        chart_paths = self.visualizer.run(clean_df, eda_results)

        # 5. Report
        logger.info("[5/5] Building report …")
        report_path = self.reporter.run(
            clean_df,
            eda_results,
            chart_paths,
            preprocess_log=self.preprocessor.processing_log,
        )

        # Export cleaned dataset
        if export_csv:
            out_csv = os.path.join(
                self.processed_dir,
                "cleaned_" + Path(src).name,
            )
            clean_df.to_csv(out_csv, index=False)
            logger.info("Cleaned data saved → %s", out_csv)

        elapsed = time.time() - t_start
        logger.info("=" * 60)
        logger.info("Pipeline COMPLETE  (%.1fs elapsed)", elapsed)
        logger.info("  Report  -> %s", report_path)
        logger.info("  Charts  -> %s  (%d files)", self.graphs_dir, len(chart_paths))
        logger.info("=" * 60)

        return {
            "raw_df":      raw_df,
            "clean_df":    clean_df,
            "eda_results": eda_results,
            "chart_paths": chart_paths,
            "report_path": report_path,
        }
