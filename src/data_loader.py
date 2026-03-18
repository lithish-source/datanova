"""
data_loader.py
--------------
DataLoader class – unified interface for ingesting data from
CSV, Excel, JSON, SQLite, public REST APIs, and web-scraped HTML tables.

Usage
-----
    loader = DataLoader(config)
    df = loader.load("data/raw/sales.csv")
    df = loader.load_from_api("https://api.example.com/data")
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads tabular data from heterogeneous sources into a pandas DataFrame."""

    # Map file extensions to reader callables
    _READERS = {
        ".csv":   "csv",
        ".tsv":   "csv",
        ".xlsx":  "excel",
        ".xls":   "excel",
        ".json":  "json",
        ".db":    "sqlite",
        ".sqlite": "sqlite",
    }

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        """
        Parameters
        ----------
        config : dict, optional
            Pipeline configuration dictionary (parsed from ``config.yaml``).
        """
        self.config = config or {}
        logger.info("DataLoader initialised.")

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def load(
        self,
        path: str,
        *,
        sheet_name: str | int = 0,
        table_name: str = "data",
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Auto-detect format from the file extension and return a DataFrame.

        Parameters
        ----------
        path : str
            Local file path.
        sheet_name : str | int
            Excel sheet selector (ignored for non-Excel files).
        table_name : str
            SQLite table name (ignored for non-SQLite files).
        **kwargs
            Forwarded to the underlying pandas reader.

        Returns
        -------
        pd.DataFrame
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Input file not found: '{path}'. "
                f"Please check the path and try again."
            )

        ext = Path(path).suffix.lower()
        fmt = self._READERS.get(ext)
        if fmt is None:
            raise ValueError(
                f"Unsupported file extension '{ext}'. "
                f"Supported: {list(self._READERS.keys())}"
            )

        logger.info("Loading file '%s' (format=%s) …", path, fmt)

        if fmt == "csv":
            df = self._load_csv(path, **kwargs)
        elif fmt == "excel":
            df = self._load_excel(path, sheet_name=sheet_name, **kwargs)
        elif fmt == "json":
            df = self._load_json(path, **kwargs)
        elif fmt == "sqlite":
            df = self._load_sqlite(path, table_name=table_name)
        else:
            raise ValueError(f"No reader implemented for format '{fmt}'.")

        logger.info("Loaded %d rows × %d columns.", *df.shape)
        return df

    def load_from_api(
        self,
        url: str,
        *,
        params: Dict[str, Any] | None = None,
        headers: Dict[str, str] | None = None,
        json_path: str | None = None,
        timeout: int = 30,
    ) -> pd.DataFrame:
        """
        Fetch JSON data from a public REST API.

        Parameters
        ----------
        url : str
            API endpoint URL.
        params : dict, optional
            Query-string parameters.
        headers : dict, optional
            HTTP headers.
        json_path : str, optional
            Dot-delimited path into the response JSON to locate the list
            of records (e.g. ``"results"`` or ``"data.items"``).
        timeout : int
            Request timeout in seconds.

        Returns
        -------
        pd.DataFrame
        """
        logger.info("Fetching data from API: %s", url)
        response = requests.get(url, params=params, headers=headers, timeout=timeout)
        response.raise_for_status()
        data = response.json()

        if json_path:
            for key in json_path.split("."):
                data = data[key]

        df = pd.json_normalize(data) if isinstance(data, list) else pd.DataFrame(data)
        logger.info("API returned %d rows × %d columns.", *df.shape)
        return df

    def scrape_table(
        self,
        url: str,
        *,
        table_index: int = 0,
        timeout: int = 30,
    ) -> pd.DataFrame:
        """
        Scrape an HTML table from a web page.

        Parameters
        ----------
        url : str
            Web page URL containing at least one ``<table>``.
        table_index : int
            0-based index of the table on the page.
        timeout : int
            Request timeout in seconds.

        Returns
        -------
        pd.DataFrame
        """
        logger.info("Scraping HTML table from: %s (index=%d)", url, table_index)
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        tables = soup.find_all("table")
        if not tables:
            raise ValueError("No <table> elements found at the URL.")
        if table_index >= len(tables):
            raise IndexError(
                f"Table index {table_index} out of range (found {len(tables)} tables)."
            )
        dfs = pd.read_html(str(tables[table_index]))
        df = dfs[0]
        logger.info("Scraped table: %d rows × %d columns.", *df.shape)
        return df

    # ------------------------------------------------------------------
    # Private readers
    # ------------------------------------------------------------------
    def _load_csv(self, path: str, **kwargs: Any) -> pd.DataFrame:
        if "encoding" in kwargs:
            return pd.read_csv(path, **kwargs)

        for enc in ["utf-8", "iso-8859-1", "cp1252"]:
            try:
                df = pd.read_csv(path, encoding=enc, **kwargs)
                logger.info("CSV loaded successfully with encoding='%s'.", enc)
                return df
            except UnicodeDecodeError:
                logger.debug("Encoding '%s' failed for '%s', trying next.", enc, path)
                continue

        logger.warning("All primary encodings failed. Falling back to utf-8 with error replacement.")
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **kwargs)

    def _load_excel(
        self, path: str, *, sheet_name: str | int = 0, **kwargs: Any
    ) -> pd.DataFrame:
        return pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl", **kwargs)

    def _load_json(self, path: str, **kwargs: Any) -> pd.DataFrame:
        if "encoding" in kwargs:
            return pd.read_json(path, **kwargs)

        for enc in ["utf-8", "iso-8859-1", "cp1252"]:
            try:
                df = pd.read_json(path, encoding=enc, **kwargs)
                logger.info("JSON loaded successfully with encoding='%s'.", enc)
                return df
            except (UnicodeDecodeError, ValueError):
                continue

        logger.warning("All JSON encodings failed. Falling back to utf-8 with replacement.")
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return pd.read_json(f, **kwargs)

    def _load_sqlite(self, path: str, *, table_name: str = "data") -> pd.DataFrame:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SQLite database not found: {path}")
        conn = sqlite3.connect(path)
        try:
            df = pd.read_sql(f"SELECT * FROM [{table_name}]", conn)
        finally:
            conn.close()
        return df
