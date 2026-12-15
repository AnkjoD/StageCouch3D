"""Lightweight SQLite persistence & student authentication for StageCoach 3D."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "stagecoach.db"


def _db_path() -> Path:
    custom = os.getenv("STAGECOACH_DB_PATH", "").strip()
    path = Path(custom) if custom else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 120_000).hex()
    return f"{salt_val}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return hmac.compare_digest(candidate, expected)


class StageCoachDB:
    """SQLite store for student accounts, auth tokens, session reports, and Q&A history."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.path = db_path or _db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_tokens (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                );
                CREATE TABLE IF NOT EXISTS session_records (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER,
                    mode TEXT NOT NULL,
                    slide_count INTEGER NOT NULL DEFAULT 0,
                    overall_score REAL NOT NULL DEFAULT 0.0,
                    delivery_score REAL NOT NULL DEFAULT 0.0,
                    content_score REAL NOT NULL DEFAULT 0.0,
                    quadrant TEXT NOT NULL DEFAULT 'NEEDS_WORK',
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS qa_answers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_id INTEGER,
                    question_id TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    score REAL NOT NULL,
                    feedback TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            # Seed 1 demo student account for zero-friction evaluation
            existing = conn.execute("SELECT id FROM users WHERE username = ?", ("student1",)).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO users (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                    ("student1", "Sinh viên Demo", _hash_password("123456"), _utc_now()),
                )

    def register_user(self, username: str, password: str, display_name: str = "") -> dict[str, Any]:
        clean_user = username.strip().lower()
        if len(clean_user) < 3:
            raise ValueError("Tên đăng nhập phải có ít nhất 3 ký tự.")
        if len(password) < 4:
            raise ValueError("Mật khẩu phải có ít nhất 4 ký tự.")
        name = display_name.strip() or clean_user

        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM users WHERE username = ?", (clean_user,)).fetchone()
            if existing is not None:
                raise ValueError("Tên đăng nhập đã tồn tại.")
            cur = conn.execute(
                "INSERT INTO users (username, display_name, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (clean_user, name, _hash_password(password), _utc_now()),
            )
            user_id = int(cur.lastrowid)
            token = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, _utc_now()),
            )
        return {
            "token": token,
            "user": {"id": user_id, "username": clean_user, "display_name": name},
        }

    def login_user(self, username: str, password: str) -> dict[str, Any]:
        clean_user = username.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, display_name, password_hash FROM users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None or not _verify_password(password, row["password_hash"]):
                raise ValueError("Sai tên đăng nhập hoặc mật khẩu.")
            token = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, row["id"], _utc_now()),
            )
            return {
                "token": token,
                "user": {"id": row["id"], "username": row["username"], "display_name": row["display_name"]},
            }

    def get_user_by_token(self, token: Optional[str]) -> Optional[dict[str, Any]]:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.display_name
                FROM auth_tokens t
                JOIN users u ON u.id = t.user_id
                WHERE t.token = ?
                """,
                (token.strip(),),
            ).fetchone()
            if row is None:
                return None
            return {"id": row["id"], "username": row["username"], "display_name": row["display_name"]}

    def save_session_report(
        self,
        session_id: str,
        user_id: Optional[int],
        slide_count: int,
        report_dict: dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_records (
                    id, user_id, mode, slide_count, overall_score,
                    delivery_score, content_score, quadrant, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    user_id = COALESCE(excluded.user_id, session_records.user_id),
                    overall_score = excluded.overall_score,
                    delivery_score = excluded.delivery_score,
                    content_score = excluded.content_score,
                    quadrant = excluded.quadrant,
                    report_json = excluded.report_json
                """,
                (
                    session_id,
                    user_id,
                    str(report_dict.get("mode", "defense_hall")),
                    int(slide_count),
                    float(report_dict.get("overall_score", 0.0)),
                    float(report_dict.get("delivery_score", 0.0)),
                    float(report_dict.get("content_score", 0.0)),
                    str(report_dict.get("quadrant", "NEEDS_WORK")),
                    json.dumps(report_dict, ensure_ascii=False),
                    _utc_now(),
                ),
            )

    def save_qa_answer(
        self,
        session_id: str,
        user_id: Optional[int],
        question_id: str,
        answer_text: str,
        score: float,
        feedback: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_answers (session_id, user_id, question_id, answer_text, score, feedback, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, user_id, question_id, answer_text, float(score), feedback, _utc_now()),
            )

    def list_history(self, user_id: Optional[int], limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, mode, slide_count, overall_score, delivery_score, content_score, quadrant, created_at
                    FROM session_records
                    WHERE user_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, mode, slide_count, overall_score, delivery_score, content_score, quadrant, created_at
                    FROM session_records
                    WHERE user_id IS NULL
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_saved_report(self, session_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT report_json FROM session_records WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["report_json"])
