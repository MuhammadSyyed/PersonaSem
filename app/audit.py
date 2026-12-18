from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from app.governance import ensure_governance_dir, governance_dir


db_path = governance_dir / "prediction_audit.db"

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    model_version TEXT NOT NULL,
    predicted_trait TEXT,
    predicted_level INTEGER,
    confidence REAL,
    warning_status TEXT NOT NULL,
    input_hash TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    ensure_governance_dir()
    conn = sqlite3.connect(db_path)
    conn.execute(CREATE_SQL)
    return conn


def hash_input(text: str) -> str:
    normalized = " ".join(str(text).strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def log_prediction(
    *,
    model_version: str,
    predicted_trait: str | None,
    predicted_level: int | None,
    confidence: float | None,
    warning_status: str,
    input_text: str,
) -> int:
    payload = (
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        model_version,
        predicted_trait,
        predicted_level,
        confidence,
        warning_status,
        hash_input(input_text),
    )
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO prediction_log (
                timestamp, model_version, predicted_trait, predicted_level,
                confidence, warning_status, input_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_history(limit: int = 100) -> pd.DataFrame:
    with _connect() as conn:
        return pd.read_sql_query(
            """
            SELECT
                id,
                timestamp,
                model_version,
                predicted_trait,
                predicted_level,
                confidence,
                warning_status,
                input_hash
            FROM prediction_log
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )


def history_count() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM prediction_log").fetchone()
    return int(row[0]) if row else 0


def audit_policy_text() -> str:
    return (
        "Optional local SQLite log of predictions. Stores metadata and a SHA-256 hash of the input; "
        f"raw text is not saved. File: `{db_path.as_posix()}`."
    )


def confidence_for_audit(result: dict[str, Any]) -> float | None:
    trait_conf = result.get("trait_confidence")
    if trait_conf is not None:
        return float(trait_conf)
    intensity_conf = result.get("intensity_confidence")
    if intensity_conf is not None:
        return float(intensity_conf)
    return None
