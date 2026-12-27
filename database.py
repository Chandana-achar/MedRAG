"""
database.py — SQLite Database for Authentication & Activity Tracking

Tables:
  1. developers     – id, dev_name, email, password_hash (bcrypt), dev_role,
                      access_level.  Seeded with the 4-member team on first run.
  2. users          – id, full_name, email, password_hash, user_role
                      (Student / Researcher), created_at.
  3. activity_logs  – id, user_id, agent_name, query_text, description,
                      papers_referenced, timestamp.

All functions are plain helpers (no ORM) to keep the footprint minimal
and avoid adding heavy dependencies.
"""

import sqlite3
import bcrypt
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Database lives next to the application source
DB_PATH = Path(__file__).resolve().parent / "data" / "medrag.db"


# ── Schema ────────────────────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE IF NOT EXISTS developers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    dev_name      TEXT    NOT NULL,
    email         TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    dev_role      TEXT    NOT NULL DEFAULT 'Developer',
    access_level  TEXT    NOT NULL DEFAULT 'admin'
);

CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT    NOT NULL,
    email         TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'Student',
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS activity_logs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER NOT NULL,
    agent_name        TEXT    NOT NULL,
    query_text        TEXT    NOT NULL DEFAULT '',
    description       TEXT    NOT NULL DEFAULT '',
    papers_referenced TEXT    NOT NULL DEFAULT '',
    timestamp         TEXT    NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id)
);
"""


# ── Initial developer team seed data ──────────────────────────────────

_DEVELOPER_SEED = [
    {
        "dev_name":     "Chandana B",
        "email":        "chandanaachar2006@gmail.com",
        "password":     "admin@123",
        "dev_role":     "Lead AI & RAG Architect",
        "access_level": "admin",
    },
    {
        "dev_name":     "Bindu D",
        "email":        "bindudevaraj117@gmail.com",
        "password":     "admin@123",
        "dev_role":     "Backend & Database Engineer",
        "access_level": "admin",
    },
    {
        "dev_name":     "Anushree Raj S R",
        "email":        "anushreemeera866@gmail.com",
        "password":     "admin@123",
        "dev_role":     "Full-Stack & UI/UX Specialist",
        "access_level": "admin",
    },
    {
        "dev_name":     "Sharanya K",
        "email":        "sharanyaacharya1410@gmail.com",
        "password":     "admin@123",
        "dev_role":     "Evaluation & Citation Specialist",
        "access_level": "admin",
    },
]


def init_db() -> None:
    """Create tables if they don't exist yet and seed developer accounts."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
        logger.info(f"Database initialised at {DB_PATH}")
    finally:
        conn.close()

    # Seed developers on first run
    _seed_developers()


def _seed_developers() -> None:
    """Insert the 4 developer accounts into both the developers AND users
    tables so they can log in through the normal auth flow and be
    recognised as developers by email."""
    conn = _get_conn()
    try:
        for dev in _DEVELOPER_SEED:
            pw_hash = bcrypt.hashpw(
                dev["password"].encode("utf-8"), bcrypt.gensalt()
            ).decode("utf-8")

            # ── Seed into developers table ────────────────────────────
            existing_dev = conn.execute(
                "SELECT id FROM developers WHERE email = ?",
                (dev["email"],),
            ).fetchone()
            if not existing_dev:
                conn.execute(
                    "INSERT INTO developers "
                    "(dev_name, email, password_hash, dev_role, access_level) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (dev["dev_name"], dev["email"], pw_hash,
                     dev["dev_role"], dev["access_level"]),
                )

            # ── Seed into users table (so login works) ────────────────
            existing_user = conn.execute(
                "SELECT id FROM users WHERE email = ?",
                (dev["email"],),
            ).fetchone()
            if not existing_user:
                conn.execute(
                    "INSERT INTO users "
                    "(name, email, password_hash, role, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (dev["dev_name"], dev["email"], pw_hash,
                     "Researcher", datetime.now().isoformat()),
                )

        conn.commit()
        logger.info("Developer accounts seeded successfully")
    except Exception as e:
        logger.error(f"Developer seeding failed: {e}")
    finally:
        conn.close()


# ── Connection helper ─────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


# ══════════════════════════════════════════════════════════════════════
#  USER HELPERS
# ══════════════════════════════════════════════════════════════════════

def create_user(name: str, email: str, password: str, role: str = "Student") -> dict | None:
    """
    Register a new user.  Returns the user dict on success, None if
    the email already exists.
    """
    pw_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, email, pw_hash, role, datetime.now().isoformat()),
        )
        conn.commit()
        return authenticate_user(email, password)
    except sqlite3.IntegrityError:
        return None
    finally:
        conn.close()


def authenticate_user(email: str, password: str) -> dict | None:
    """
    Verify credentials.  Returns a dict with user info (no hash) on
    success, None on failure.
    """
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id, name, email, password_hash, role, created_at FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if row is None:
            return None
        if bcrypt.checkpw(password.encode("utf-8"), row["password_hash"].encode("utf-8")):
            return {
                "id": row["id"],
                "name": row["name"],
                "email": row["email"],
                "role": row["role"],
                "created_at": row["created_at"],
            }
        return None
    finally:
        conn.close()


# ══════════════════════════════════════════════════════════════════════
#  DEVELOPER HELPERS
# ══════════════════════════════════════════════════════════════════════

def authenticate_developer(email: str, password: str) -> dict | None:
    """
    Authenticate against the developers table.
    Returns a dict with developer info on success, None on failure.
    """
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id, dev_name, email, password_hash, dev_role, access_level "
            "FROM developers WHERE email = ?",
            (email,),
        ).fetchone()
        if row is None:
            return None
        if bcrypt.checkpw(password.encode("utf-8"), row["password_hash"].encode("utf-8")):
            return {
                "id": row["id"],
                "dev_name": row["dev_name"],
                "email": row["email"],
                "dev_role": row["dev_role"],
                "access_level": row["access_level"],
            }
        return None
    finally:
        conn.close()


def is_developer(email: str) -> bool:
    """Check whether a given email belongs to a developer account."""
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id FROM developers WHERE email = ?", (email,),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def get_all_developers() -> list[dict]:
    """Return all developer accounts (without password hashes)."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT id, dev_name, email, dev_role, access_level FROM developers"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ══════════════════════════════════════════════════════════════════════
#  ACTIVITY LOGGING
# ══════════════════════════════════════════════════════════════════════

def log_activity(
    user_id: int,
    agent_name: str,
    query_text: str = "",
    description: str = "",
    papers_referenced: str = "",
) -> None:
    """Insert one activity log row.  Fire-and-forget — errors are logged
    but never bubble up so they cannot break the RAG pipeline."""
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO activity_logs "
            "(user_id, agent_name, query_text, description, papers_referenced, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, agent_name, query_text, description, papers_referenced,
             datetime.now().isoformat()),
        )
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Activity log write failed: {e}")


def get_user_activities(user_id: int, limit: int = 50) -> list[dict]:
    """Return the most recent activity logs for a user."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM activity_logs WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ── Admin / Portal query helpers ──────────────────────────────────────

def get_all_users() -> list[dict]:
    """Return all registered users (without password hashes)."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT id, name, email, role, created_at FROM users ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_activity_logs() -> list[dict]:
    """Return all activity logs joined with the user's name and role."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT a.id, u.name AS user_name, u.role AS user_role, "
            "a.agent_name, a.query_text, a.description, "
            "a.papers_referenced, a.timestamp "
            "FROM activity_logs a "
            "JOIN users u ON a.user_id = u.id "
            "ORDER BY a.timestamp DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_user_count_by_role() -> dict:
    """Return {'Student': N, 'Researcher': M}."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT role, COUNT(*) AS cnt FROM users GROUP BY role"
        ).fetchall()
        return {r["role"]: r["cnt"] for r in rows}
    finally:
        conn.close()


def get_total_activity_count() -> int:
    """Return the total number of activity log entries."""
    conn = _get_conn()
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM activity_logs").fetchone()
        return row["cnt"]
    finally:
        conn.close()
