"""Offline feature store: a parquet table queried through DuckDB.

The offline table is the training source; the online store (``fdm.features.online``) serves the
same definitions at request time. Both carry :data:`FEATURE_VERSION`; a model bundle records the
version it was trained on and serving refuses to load a model trained on a different version.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from fdm.features.definitions import FEATURE_NAMES, FEATURE_VERSION


class OfflineFeatureStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "features.parquet"
        self.meta_path = root / "features.json"

    def write(self, features: pd.DataFrame) -> Path:
        missing = [c for c in ["txn_id", "ts", *FEATURE_NAMES] if c not in features.columns]
        if missing:
            raise ValueError(f"feature frame is missing columns: {missing[:5]}")
        self.root.mkdir(parents=True, exist_ok=True)
        features.to_parquet(self.path, index=False)
        self.meta_path.write_text(json.dumps({
            "feature_version": FEATURE_VERSION,
            "n_rows": int(len(features)),
            "features": FEATURE_NAMES,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }, indent=2))
        return self.path

    def version(self) -> str:
        return str(json.loads(self.meta_path.read_text())["feature_version"])

    def read(self, start: datetime | pd.Timestamp | None = None, end: datetime | pd.Timestamp | None = None,
             columns: list[str] | None = None) -> pd.DataFrame:
        """Rows with ``start <= ts < end`` (either bound optional), ordered by time."""
        if not self.path.exists():
            raise FileNotFoundError(f"offline store is empty: run `fdm features` first ({self.path})")
        cols = ", ".join(f'"{c}"' for c in (columns or ["txn_id", "ts", *FEATURE_NAMES]))
        where, params = [], []
        if start is not None:
            where.append("ts >= ?")
            params.append(pd.Timestamp(start).to_pydatetime())
        if end is not None:
            where.append("ts < ?")
            params.append(pd.Timestamp(end).to_pydatetime())
        sql = f"SELECT {cols} FROM read_parquet(?)"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts"
        con = duckdb.connect()
        try:
            return con.execute(sql, [self.path.as_posix(), *params]).df()
        finally:
            con.close()
