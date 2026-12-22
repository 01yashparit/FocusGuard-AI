from pathlib import Path
import tempfile
import unittest

from analytics.reports import (
    calculate_focus_estimate,
    export_sessions_csv,
    format_duration,
    summarize_sessions,
)
from core.behaviour_engine import BehaviourState
from database.db import Database, DatabaseError
from database.session_repository import SessionRepository
from services.session_service import SessionService


class DatabaseAndAnalyticsTests(unittest.TestCase):
    def test_session_lifecycle_persistence_and_csv_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "test_focusguard.db")
            db = Database(db_path)
            db.initialize()
            repo = SessionRepository(db)

            session = SessionService()
            session.start(timestamp=0.0)
            session.record_state(BehaviourState.FOCUSED, 0.0, blink_count=1)
            session.record_state(BehaviourState.DISTRACTED, 60.0, blink_count=4, alert_triggered=True)
            session.record_state(BehaviourState.UNKNOWN, 80.0, blink_count=4)
            record = session.stop(timestamp=100.0)

            self.assertAlmostEqual(record.focused_duration, 60.0, places=6)
            self.assertAlmostEqual(record.distracted_duration, 20.0, places=6)
            self.assertAlmostEqual(record.unknown_duration, 20.0, places=6)
            self.assertEqual(record.distraction_events, 1)
            self.assertEqual(record.alert_count, 1)
            self.assertEqual(record.blink_count, 4)

            # Focus estimate excludes UNKNOWN: 60 / (60 + 20) * 100 = 75.0%.
            est = calculate_focus_estimate(record)
            self.assertIsNotNone(est)
            assert est is not None
            self.assertAlmostEqual(est, 75.0, places=6)

            saved_id = repo.save_session(record)
            self.assertGreater(saved_id, 0)

            fetched = repo.get_session(saved_id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertAlmostEqual(fetched.focused_duration, 60.0, places=6)

            sessions = repo.list_sessions()
            self.assertEqual(len(sessions), 1)
            summary = summarize_sessions(sessions)
            self.assertEqual(summary.session_count, 1)
            self.assertAlmostEqual(summary.total_duration, 100.0, places=6)
            self.assertEqual(format_duration(summary.total_duration), "00:01:40")

            repo.save_setting("camera_index", "1")
            repo.save_setting("voice_alerts_enabled", "False")
            settings = repo.load_settings()
            self.assertEqual(settings["camera_index"], "1")
            self.assertEqual(settings["voice_alerts_enabled"], "False")

            csv_path = export_sessions_csv(sessions, Path(tmpdir) / "export.csv")
            self.assertTrue(csv_path.is_file())
            content = csv_path.read_text(encoding="utf-8")
            self.assertIn("focus_estimate_pct", content)
            self.assertIn("75.0", content)

    def test_zero_valid_time_returns_none_estimate(self) -> None:
        session = SessionService()
        session.start(timestamp=0.0)
        session.record_state(BehaviourState.UNKNOWN, 0.0)
        record = session.stop(timestamp=10.0)
        self.assertIsNone(calculate_focus_estimate(record))

    def test_database_error_handling(self) -> None:
        # Opening a directory path as SQLite database raises DatabaseError.
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_db = Database(tmpdir)
            with self.assertRaises(DatabaseError):
                bad_db.initialize()


if __name__ == "__main__":
    unittest.main()
