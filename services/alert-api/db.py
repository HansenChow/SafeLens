"""SQLite storage layer for SafeLens alert records."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AlertDatabase:
    """Lightweight SQLite store with WAL mode for concurrent API reads and writes."""

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL DEFAULT '',
                    event_type TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    description TEXT NOT NULL DEFAULT '',
                    confirmed INTEGER NOT NULL DEFAULT 1,
                    image_path TEXT,
                    video_path TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_created_at ON alerts(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_camera_event ON alerts(camera_id, event_type)"
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            meta = {}
        return {
            "id": row["id"],
            "camera_id": row["camera_id"],
            "camera_name": row["camera_name"],
            "event_type": row["event_type"],
            "confidence": float(row["confidence"]),
            "description": row["description"],
            "confirmed": bool(row["confirmed"]),
            "image_path": row["image_path"],
            "video_path": row["video_path"],
            "metadata": meta,
            "created_at": row["created_at"],
        }

    def insert_alert(
        self,
        camera_id: str,
        camera_name: str,
        event_type: str,
        confidence: float,
        description: str,
        confirmed: bool = True,
        image_path: str | None = None,
        video_path: str | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        ts = created_at or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        meta_str = json.dumps(metadata or {}, ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts (
                    camera_id, camera_name, event_type, confidence, description,
                    confirmed, image_path, video_path, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    camera_id,
                    camera_name,
                    event_type,
                    float(confidence),
                    description,
                    1 if confirmed else 0,
                    image_path,
                    video_path,
                    meta_str,
                    ts,
                ),
            )
            alert_id = cur.lastrowid
            conn.commit()
            row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            assert row is not None
            return self._row_to_dict(row)

    def list_alerts(
        self,
        page: int = 1,
        page_size: int = 20,
        camera_id: str | None = None,
        event_type: str | None = None,
    ) -> dict[str, Any]:
        page = max(1, int(page))
        page_size = max(1, min(100, int(page_size)))
        offset = (page - 1) * page_size

        where_clauses: list[str] = []
        params: list[Any] = []
        if camera_id:
            where_clauses.append("camera_id = ?")
            params.append(camera_id)
        if event_type:
            where_clauses.append("event_type = ?")
            params.append(event_type)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        with self._connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM alerts {where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"SELECT * FROM alerts {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()

        return {
            "items": [self._row_to_dict(r) for r in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    def get_alert(self, alert_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
            return self._row_to_dict(row) if row else None
