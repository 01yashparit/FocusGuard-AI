"""Repository for FocusGuard AI session summaries and settings."""

from dataclasses import dataclass
import sqlite3

from database.db import Database, DatabaseError


@dataclass(frozen=True)
class SessionRecord:
    """Stored aggregate summary for a single study monitoring session."""

    id: int | None
    started_at: str
    ended_at: str | None
    total_duration: float
    focused_duration: float
    distracted_duration: float
    drowsiness_duration: float
    phone_duration: float
    away_duration: float
    unknown_duration: float
    blink_count: int
    distraction_events: int
    drowsiness_events: int
    phone_events: int
    away_events: int
    alert_count: int
    focus_estimate_pct: float | None


class SessionRepository:
    """Persist and retrieve session summaries and application settings."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def save_session(self, record: SessionRecord) -> int:
        """Insert a session record and return its database row ID."""
        try:
            with self.database.connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO sessions (
                        started_at, ended_at, total_duration,
                        focused_duration, distracted_duration, drowsiness_duration,
                        phone_duration, away_duration, unknown_duration,
                        blink_count, distraction_events, drowsiness_events,
                        phone_events, away_events, alert_count, focus_estimate_pct
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.started_at,
                        record.ended_at,
                        record.total_duration,
                        record.focused_duration,
                        record.distracted_duration,
                        record.drowsiness_duration,
                        record.phone_duration,
                        record.away_duration,
                        record.unknown_duration,
                        record.blink_count,
                        record.distraction_events,
                        record.drowsiness_events,
                        record.phone_events,
                        record.away_events,
                        record.alert_count,
                        record.focus_estimate_pct,
                    ),
                )
                conn.commit()
                return int(cursor.lastrowid or 0)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to save session: {exc}") from exc

    def list_sessions(self, limit: int = 50) -> list[SessionRecord]:
        """Return recent session records newest-first."""
        try:
            with self.database.connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM sessions ORDER BY id DESC LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
            return [self._row_to_record(row) for row in rows]
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to list sessions: {exc}") from exc

    def get_session(self, session_id: int) -> SessionRecord | None:
        """Retrieve a single session record by ID, or None if not found."""
        try:
            with self.database.connect() as conn:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE id = ?",
                    (int(session_id),),
                ).fetchone()
            return self._row_to_record(row) if row is not None else None
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to retrieve session {session_id}: {exc}") from exc

    def save_setting(self, key: str, value: str) -> None:
        """Upsert a single key/value setting."""
        try:
            with self.database.connect() as conn:
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(key), str(value)),
                )
                conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to save setting '{key}': {exc}") from exc

    def load_settings(self) -> dict[str, str]:
        """Return all persisted settings as a string dictionary."""
        try:
            with self.database.connect() as conn:
                rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {str(row["key"]): str(row["value"]) for row in rows}
        except sqlite3.Error as exc:
            raise DatabaseError(f"Unable to load settings: {exc}") from exc

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SessionRecord:
        return SessionRecord(
            id=int(row["id"]),
            started_at=str(row["started_at"]),
            ended_at=str(row["ended_at"]) if row["ended_at"] is not None else None,
            total_duration=float(row["total_duration"]),
            focused_duration=float(row["focused_duration"]),
            distracted_duration=float(row["distracted_duration"]),
            drowsiness_duration=float(row["drowsiness_duration"]),
            phone_duration=float(row["phone_duration"]),
            away_duration=float(row["away_duration"]),
            unknown_duration=float(row["unknown_duration"]),
            blink_count=int(row["blink_count"]),
            distraction_events=int(row["distraction_events"]),
            drowsiness_events=int(row["drowsiness_events"]),
            phone_events=int(row["phone_events"]),
            away_events=int(row["away_events"]),
            alert_count=int(row["alert_count"]),
            focus_estimate_pct=(
                float(row["focus_estimate_pct"])
                if row["focus_estimate_pct"] is not None
                else None
            ),
        )
