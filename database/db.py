"""SQLite database initialization and connection management for FocusGuard AI.

Stores session metadata, state durations, event counts, and user settings only.
Never stores webcam frames, videos, or face images.
"""

from pathlib import Path
import sqlite3

from config import DATABASE_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    total_duration REAL NOT NULL DEFAULT 0.0,
    focused_duration REAL NOT NULL DEFAULT 0.0,
    distracted_duration REAL NOT NULL DEFAULT 0.0,
    drowsiness_duration REAL NOT NULL DEFAULT 0.0,
    phone_duration REAL NOT NULL DEFAULT 0.0,
    away_duration REAL NOT NULL DEFAULT 0.0,
    unknown_duration REAL NOT NULL DEFAULT 0.0,
    blink_count INTEGER NOT NULL DEFAULT 0,
    distraction_events INTEGER NOT NULL DEFAULT 0,
    drowsiness_events INTEGER NOT NULL DEFAULT 0,
    phone_events INTEGER NOT NULL DEFAULT 0,
    away_events INTEGER NOT NULL DEFAULT 0,
    alert_count INTEGER NOT NULL DEFAULT 0,
    focus_estimate_pct REAL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class DatabaseError(RuntimeError):
    """Raised when a local SQLite operation fails."""


class Database:
    """Manage a local SQLite database file and schema."""

    def __init__(self, db_path: str = DATABASE_PATH) -> None:
        self.db_path = db_path

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection, creating parent directories if needed."""
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            return conn
        except (OSError, sqlite3.Error) as exc:
            raise DatabaseError(f"Unable to open database '{self.db_path}': {exc}") from exc

    def initialize(self) -> None:
        """Create required tables if they do not exist."""
        try:
            with self.connect() as conn:
                conn.executescript(SCHEMA_SQL)
                conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to initialize database schema: {exc}") from exc
