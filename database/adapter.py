from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterable

import pandas as pd


@dataclass(slots=True)
class SQLiteAdapter:
    db_path: Path
    raw_csv_path: Path | None = None
    processed_csv_path: Path | None = None

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def ensure_database(self) -> None:
        with self.connect() as connection:
            self._ensure_raw_table(connection)
            self._ensure_processed_table(connection)

    def _ensure_raw_table(self, connection: sqlite3.Connection) -> None:
        if self.raw_csv_path is None or not self.raw_csv_path.exists():
            return
        frame = pd.read_csv(self.raw_csv_path, parse_dates=["Date"])
        frame.to_sql("raw_observations", connection, if_exists="replace", index=False)

    def _ensure_processed_table(self, connection: sqlite3.Connection) -> None:
        if self.processed_csv_path is None or not self.processed_csv_path.exists():
            return
        frame = pd.read_csv(self.processed_csv_path, parse_dates=["Date"])
        frame.to_sql("processed_observations", connection, if_exists="replace", index=False)

    def table_exists(self, table_name: str) -> bool:
        with self.connect() as connection:
            cursor = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            )
            return cursor.fetchone() is not None

    def load_frame(self, table_name: str) -> pd.DataFrame:
        with self.connect() as connection:
            return pd.read_sql_query(f"SELECT * FROM {table_name}", connection)

    def row_count(self, table_name: str) -> int:
        with self.connect() as connection:
            cursor = connection.execute(f"SELECT COUNT(*) AS n FROM {table_name}")
            row = cursor.fetchone()
            return int(row["n"] if row is not None else 0)

    def execute(self, sql: str, params: Iterable | None = None) -> list[tuple]:
        with self.connect() as connection:
            cursor = connection.execute(sql, tuple(params or ()))
            rows = cursor.fetchall()
            return [tuple(row) for row in rows]
