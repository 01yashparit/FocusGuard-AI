import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from config import AppConfig


class DashboardTests(unittest.TestCase):
    def test_dashboard_controls_mute_and_shutdown(self) -> None:
        try:
            from PySide6.QtWidgets import QApplication
            from interface.dashboard import FocusGuardDashboard
            from interface.worker import MonitoringSnapshot
        except ImportError:
            self.skipTest("PySide6 is not installed in this environment.")

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = AppConfig(
                database_path=str(Path(tmpdir) / "ui_test.db"),
                exports_dir=str(Path(tmpdir) / "exports"),
                voice_alerts_enabled=True,
            )
            window = FocusGuardDashboard(cfg)
            self.assertTrue(window.start_btn.isEnabled())
            self.assertFalse(window.stop_btn.isEnabled())
            self.assertEqual(window.mute_btn.text(), "Mute Alerts")

            window.toggle_mute()
            self.assertEqual(window.mute_btn.text(), "Unmute Alerts")

            window._on_metrics(
                MonitoringSnapshot(
                    behaviour_state="FOCUSED",
                    face_status="FACE DETECTED",
                    eye_state="OPEN",
                    ear_avg=0.31,
                    blink_count=3,
                    drowsiness_state="NORMAL",
                    head_direction="FORWARD",
                    distraction_state="NORMAL",
                    phone_state="NOT_DETECTED",
                    fps=12.3,
                    elapsed_seconds=65.0,
                    alert_message=None,
                )
            )
            self.assertEqual(window.timer_label.text(), "00:01:05")
            self.assertEqual(window.state_badge.text(), "FOCUSED")
            self.assertIn("12.3", window.fps_label.text())
            self.assertFalse(window.alert_banner.isVisible())

            window.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
