"""SQLite persistence for accounts and user-scoped scan history."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def _connect(db_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: str | Path) -> None:
    path = str(db_path)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                url TEXT NOT NULL,
                prediction TEXT NOT NULL CHECK (prediction IN ('Safe', 'Phishing')),
                confidence REAL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
            CREATE INDEX IF NOT EXISTS idx_scans_user_created
                ON scans(user_id, created_at DESC);
            """
        )


def create_user(db_path: str | Path, username: str, email: str, password_hash: str) -> int:
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username.strip(), email.strip(), password_hash),
        )
        return int(cursor.lastrowid)


def get_user_by_username(db_path: str | Path, username: str) -> dict[str, Any] | None:
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT id, username, email, password_hash, created_at FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(db_path: str | Path, user_id: int) -> dict[str, Any] | None:
    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def add_scan(
    db_path: str | Path,
    user_id: int,
    url: str,
    prediction: str,
    confidence: float | None,
    model_version: str,
) -> int:
    with _connect(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO scans (user_id, url, prediction, confidence, model_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, url, prediction, confidence, model_version),
        )
        return int(cursor.lastrowid)


def list_scans(
    db_path: str | Path,
    user_id: int,
    *,
    search: str = "",
    prediction: str = "All",
    limit: int = 500,
) -> list[dict[str, Any]]:
    conditions = ["user_id = ?"]
    parameters: list[Any] = [user_id]
    if search:
        conditions.append("url LIKE ?")
        parameters.append(f"%{search}%")
    if prediction in {"Safe", "Phishing"}:
        conditions.append("prediction = ?")
        parameters.append(prediction)
    parameters.append(limit)
    with _connect(db_path) as connection:
        rows = connection.execute(
            f"""
            SELECT id, url, prediction, confidence, model_version, created_at
            FROM scans WHERE {' AND '.join(conditions)}
            ORDER BY created_at DESC, id DESC LIMIT ?
            """,
            parameters,
        ).fetchall()
    return [dict(row) for row in rows]


def delete_scan(db_path: str | Path, user_id: int, scan_id: int) -> bool:
    with _connect(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM scans WHERE id = ? AND user_id = ?", (scan_id, user_id)
        )
        return cursor.rowcount == 1


def clear_scan_history(db_path: str | Path, user_id: int) -> int:
    with _connect(db_path) as connection:
        cursor = connection.execute("DELETE FROM scans WHERE user_id = ?", (user_id,))
        return cursor.rowcount


def get_scan_stats(db_path: str | Path, user_id: int) -> dict[str, int]:
    with _connect(db_path) as connection:
        row = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(CASE WHEN prediction = 'Safe' THEN 1 ELSE 0 END) AS safe,
                   SUM(CASE WHEN prediction = 'Phishing' THEN 1 ELSE 0 END) AS phishing
            FROM scans WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
    return {key: int(row[key] or 0) for key in ("total", "safe", "phishing")}


def get_daily_scan_counts(db_path: str | Path, user_id: int) -> list[dict[str, Any]]:
    with _connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT substr(created_at, 1, 10) AS day, prediction, COUNT(*) AS count
            FROM scans WHERE user_id = ?
            GROUP BY day, prediction ORDER BY day
            """,
            (user_id,),
        ).fetchall()
    return [dict(row) for row in rows]
