"""Local SQLite persistence package for FocusGuard AI."""

from database.db import Database, DatabaseError
from database.session_repository import SessionRecord, SessionRepository

__all__ = [
    "Database",
    "DatabaseError",
    "SessionRecord",
    "SessionRepository",
]
