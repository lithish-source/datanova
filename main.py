"""
main.py
-------
CLI entry point – run the complete data pipeline end-to-end.

Usage
-----
    python main.py                         # uses default file from config.yaml
    python main.py --input  path/to/file.csv
    python main.py --config custom.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
def _setup_logging(level: str = "INFO", log_file: str = "logs/pipeline.log") -> None:
    """Configure root logger to write to console + rotating file."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataNova – Automated Data Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Path to input data file (CSV / Excel / JSON / SQLite).",
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate the sample dataset before running the pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # Optionally generate sample data first
    if args.generate_sample:
        print("Generating sample dataset …")
        import generate_sample_data  # noqa: F401

    # Bootstrap pipeline
    from src.publisher import PipelineController

    ctrl = PipelineController.from_config_file(args.config)
    _setup_logging(
        level   = ctrl.config.get("logging", {}).get("level", "INFO"),
        log_file= ctrl.config.get("logging", {}).get("log_file", "logs/pipeline.log"),
    )

    results = ctrl.run(input_path=args.input)

    print("\n" + "=" * 55)
    print("  ✅  Pipeline complete!")
    print(f"  📄  Report  → {results['report_path']}")
    print(f"  🖼️   Charts  → {ctrl.graphs_dir}  ({len(results['chart_paths'])} files)")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
