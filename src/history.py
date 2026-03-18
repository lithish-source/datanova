"""
history.py
----------
Pipeline run history tracker using SQLite.

Stores metadata about each pipeline run (user, filename, stats, paths)
in the shared ``data/datanova.db`` database.

Usage
-----
    from src.history import HistoryManager
    history = HistoryManager()
    history.save_run("alice", "sales.csv", 1000, 15, 9, "outputs/reports/eda_report.html")
    runs = history.get_runs("alice")
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_DB = "data/datanova.db"


class HistoryManager:
    """SQLite-backed pipeline run history tracker."""

    def __init__(self, db_path: str = _DEFAULT_DB) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info("HistoryManager initialised (db=%s).", db_path)

    # ------------------------------------------------------------------
    # Database setup
    # ------------------------------------------------------------------
    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # dict-like access
        return conn

    def _init_db(self) -> None:
        """Create the history table if it does not exist."""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT    NOT NULL,
                    filename      TEXT    NOT NULL,
                    run_at        TEXT    NOT NULL,
                    rows_count    INTEGER,
                    cols_count    INTEGER,
                    charts_count  INTEGER,
                    report_path   TEXT,
                    elapsed_secs  REAL
                )
            """)
            conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def save_run(
        self,
        username: str,
        filename: str,
        rows: int,
        cols: int,
        charts: int,
        report_path: str,
        elapsed: float = 0.0,
    ) -> int:
        """
        Record a pipeline run.

        Returns
        -------
        int : the row ID of the new history entry.
        """
        with self._get_conn() as conn:
            cursor = conn.execute(
                """INSERT INTO history
                   (username, filename, run_at, rows_count, cols_count,
                    charts_count, report_path, elapsed_secs)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    username.strip().lower(),
                    filename,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    rows,
                    cols,
                    charts,
                    report_path,
                    round(elapsed, 2),
                ),
            )
            conn.commit()
            run_id = cursor.lastrowid

        logger.info("History saved: run #%d for user '%s'.", run_id, username)
        return run_id

    def get_runs(
        self, username: str, limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Retrieve past pipeline runs for a user, newest first.

        Returns
        -------
        list of dicts with keys: id, filename, run_at, rows_count,
        cols_count, charts_count, report_path, elapsed_secs
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                """SELECT id, filename, run_at, rows_count, cols_count,
                          charts_count, report_path, elapsed_secs
                   FROM history
                   WHERE username = ?
                   ORDER BY id DESC
                   LIMIT ?""",
                (username.strip().lower(), limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_total_runs(self, username: str) -> int:
        """Count total pipeline runs for a user."""
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM history WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()
        return row[0] if row else 0

    def get_all_runs_count(self) -> int:
        """Count total pipeline runs across all users."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT COUNT(*) FROM history").fetchone()
        return row[0] if row else 0
