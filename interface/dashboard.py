"""PySide6 desktop dashboard for FocusGuard AI."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from analytics.reports import (
    export_sessions_csv,
    format_duration,
    summarize_sessions,
)
from config import AppConfig
from database.db import Database, DatabaseError
from database.session_repository import SessionRecord, SessionRepository
from interface.components import (
    DARK_THEME_QSS,
    STATE_HEX_COLORS,
    StateBarChartWidget,
)
from interface.worker import MonitoringSnapshot, MonitoringWorker


class SettingsDialog(QDialog):
    """Configurable camera, detection threshold, and alert settings."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("FocusGuard AI — Settings")
        self.setMinimumWidth(360)
        self.setStyleSheet(DARK_THEME_QSS)

        layout = QFormLayout(self)
        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 10)
        self.camera_spin.setValue(config.camera_index)
        layout.addRow("Camera Index:", self.camera_spin)

        self.ear_closed_spin = QDoubleSpinBox()
        self.ear_closed_spin.setRange(0.05, 0.50)
        self.ear_closed_spin.setSingleStep(0.01)
        self.ear_closed_spin.setValue(config.ear_closed_threshold)
        layout.addRow("EAR Closed Threshold:", self.ear_closed_spin)

        self.ear_open_spin = QDoubleSpinBox()
        self.ear_open_spin.setRange(0.10, 0.60)
        self.ear_open_spin.setSingleStep(0.01)
        self.ear_open_spin.setValue(config.ear_open_threshold)
        layout.addRow("EAR Open Threshold:", self.ear_open_spin)

        self.drowsy_spin = QDoubleSpinBox()
        self.drowsy_spin.setRange(0.5, 10.0)
        self.drowsy_spin.setSingleStep(0.5)
        self.drowsy_spin.setValue(config.drowsiness_closure_threshold)
        layout.addRow("Drowsiness Closure (s):", self.drowsy_spin)

        self.yaw_spin = QDoubleSpinBox()
        self.yaw_spin.setRange(5.0, 60.0)
        self.yaw_spin.setValue(config.yaw_threshold)
        layout.addRow("Yaw Threshold (deg):", self.yaw_spin)

        self.phone_conf_spin = QDoubleSpinBox()
        self.phone_conf_spin.setRange(0.10, 0.95)
        self.phone_conf_spin.setSingleStep(0.05)
        self.phone_conf_spin.setValue(config.phone_confidence_threshold)
        layout.addRow("Phone Confidence:", self.phone_conf_spin)

        self.cooldown_spin = QDoubleSpinBox()
        self.cooldown_spin.setRange(0.0, 120.0)
        self.cooldown_spin.setValue(config.alert_cooldown)
        layout.addRow("Alert Cooldown (s):", self.cooldown_spin)

        self.voice_check = QCheckBox("Enable offline voice alerts")
        self.voice_check.setChecked(config.voice_alerts_enabled)
        layout.addRow("", self.voice_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def build_config(self, base: AppConfig) -> AppConfig:
        closed = self.ear_closed_spin.value()
        opened = max(closed, self.ear_open_spin.value())
        return replace(
            base,
            camera_index=self.camera_spin.value(),
            ear_closed_threshold=closed,
            ear_open_threshold=opened,
            drowsiness_closure_threshold=self.drowsy_spin.value(),
            yaw_threshold=self.yaw_spin.value(),
            phone_confidence_threshold=self.phone_conf_spin.value(),
            alert_cooldown=self.cooldown_spin.value(),
            voice_alerts_enabled=self.voice_check.isChecked(),
        )


class HistoryDialog(QDialog):
    """Display session history, aggregate chart, and CSV export."""

    def __init__(
        self,
        records: list[SessionRecord],
        exports_dir: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("FocusGuard AI — Session History & Analytics")
        self.resize(780, 520)
        self.setStyleSheet(DARK_THEME_QSS)
        self._records = records
        self._exports_dir = exports_dir

        layout = QVBoxLayout(self)
        summary = summarize_sessions(records)
        est_text = (
            f"{summary.focus_estimate_pct:.1f}%"
            if summary.focus_estimate_pct is not None
            else "--"
        )
        header = QLabel(
            f"Sessions: {summary.session_count}  |  "
            f"Total: {format_duration(summary.total_duration)}  |  "
            f"Focus Estimate: {est_text}  |  "
            f"Alerts: {summary.total_alerts}"
        )
        header.setStyleSheet("font-weight: 600; font-size: 14px;")
        layout.addWidget(header)

        disclaimer = QLabel(
            "Note: Focus Estimate = Focused Time / Valid Monitored Time x 100. "
            "It reflects observable posture indicators, not actual cognitive attention."
        )
        disclaimer.setObjectName("disclaimer")
        layout.addWidget(disclaimer)

        chart = StateBarChartWidget()
        chart.set_data(
            [
                ("FOCUSED", summary.focused_duration, STATE_HEX_COLORS["FOCUSED"]),
                ("DISTRACTED", summary.distracted_duration, STATE_HEX_COLORS["DISTRACTED"]),
                ("DROWSINESS", summary.drowsiness_duration, STATE_HEX_COLORS["POSSIBLE_DROWSINESS"]),
                ("PHONE", summary.phone_duration, STATE_HEX_COLORS["PHONE_DETECTED"]),
                ("AWAY", summary.away_duration, STATE_HEX_COLORS["AWAY"]),
                ("UNKNOWN", summary.unknown_duration, STATE_HEX_COLORS["UNKNOWN"]),
            ]
        )
        layout.addWidget(chart)

        table = QTableWidget(len(records), 7)
        table.setHorizontalHeaderLabels(
            ["ID", "Started (UTC)", "Duration", "Focused", "Alerts", "Blinks", "Focus Est."]
        )
        for row_idx, r in enumerate(records):
            table.setItem(row_idx, 0, QTableWidgetItem(str(r.id or "")))
            table.setItem(row_idx, 1, QTableWidgetItem(r.started_at[:19].replace("T", " ")))
            table.setItem(row_idx, 2, QTableWidgetItem(format_duration(r.total_duration)))
            table.setItem(row_idx, 3, QTableWidgetItem(format_duration(r.focused_duration)))
            table.setItem(row_idx, 4, QTableWidgetItem(str(r.alert_count)))
            table.setItem(row_idx, 5, QTableWidgetItem(str(r.blink_count)))
            pct = f"{r.focus_estimate_pct:.1f}%" if r.focus_estimate_pct is not None else "--"
            table.setItem(row_idx, 6, QTableWidgetItem(pct))
        table.resizeColumnsToContents()
        layout.addWidget(table)

        btn_row = QHBoxLayout()
        export_btn = QPushButton("Export CSV")
        export_btn.clicked.connect(self._export_csv)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row.addStretch()
        btn_row.addWidget(export_btn)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _export_csv(self) -> None:
        default_path = str(Path(self._exports_dir) / "focusguard_sessions.csv")
        target, _ = QFileDialog.getSaveFileName(
            self, "Export Sessions CSV", default_path, "CSV Files (*.csv)"
        )
        if not target:
            return
        try:
            saved = export_sessions_csv(self._records, target)
            QMessageBox.information(self, "Export Complete", f"Saved CSV to:\n{saved}")
        except OSError as exc:
            QMessageBox.warning(self, "Export Failed", f"Could not export CSV:\n{exc}")


class FocusGuardDashboard(QMainWindow):
    """Main desktop dashboard integrating live preview, controls, and analytics."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.setWindowTitle("FocusGuard AI")
        self.resize(1120, 740)
        self.setStyleSheet(DARK_THEME_QSS)

        self._db = Database(self.config.database_path)
        self._repo = SessionRepository(self._db)
        self._db_error: str | None = None
        try:
            self._db.initialize()
            self._apply_saved_settings()
        except DatabaseError as exc:
            self._db_error = str(exc)

        self._worker: MonitoringWorker | None = None
        self._muted = not self.config.voice_alerts_enabled
        self._build_ui()
        if self._db_error:
            self._show_error(f"Database error: {self._db_error}")

    def _apply_saved_settings(self) -> None:
        saved = self._repo.load_settings()
        if not saved:
            return
        try:
            self.config = replace(
                self.config,
                camera_index=int(saved.get("camera_index", self.config.camera_index)),
                ear_closed_threshold=float(
                    saved.get("ear_closed_threshold", self.config.ear_closed_threshold)
                ),
                ear_open_threshold=float(
                    saved.get("ear_open_threshold", self.config.ear_open_threshold)
                ),
                drowsiness_closure_threshold=float(
                    saved.get(
                        "drowsiness_closure_threshold",
                        self.config.drowsiness_closure_threshold,
                    )
                ),
                yaw_threshold=float(saved.get("yaw_threshold", self.config.yaw_threshold)),
                phone_confidence_threshold=float(
                    saved.get(
                        "phone_confidence_threshold",
                        self.config.phone_confidence_threshold,
                    )
                ),
                alert_cooldown=float(saved.get("alert_cooldown", self.config.alert_cooldown)),
                voice_alerts_enabled=(
                    saved.get("voice_alerts_enabled", str(self.config.voice_alerts_enabled))
                    == "True"
                ),
            )
        except (ValueError, TypeError):
            pass

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(12)

        # Header
        header = QHBoxLayout()
        title = QLabel("FocusGuard AI")
        title.setObjectName("title")
        header.addWidget(title)
        header.addStretch()
        self.history_btn = QPushButton("History / Analytics")
        self.history_btn.clicked.connect(self.open_history)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.clicked.connect(self.open_settings)
        header.addWidget(self.history_btn)
        header.addWidget(self.settings_btn)
        main_layout.addLayout(header)

        # Content row: Preview + Session sidebar
        content = QHBoxLayout()
        content.setSpacing(12)

        self.preview_label = QLabel("Camera idle. Click Start Session to begin.")
        self.preview_label.setObjectName("preview")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(680, 420)
        content.addWidget(self.preview_label, stretch=3)

        sidebar = QFrame()
        sidebar.setObjectName("card")
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(16, 16, 16, 16)
        side_layout.setSpacing(12)

        side_title = QLabel("SESSION")
        side_title.setObjectName("sectionTitle")
        side_layout.addWidget(side_title)

        self.timer_label = QLabel("00:00:00")
        self.timer_label.setObjectName("metric")
        side_layout.addWidget(self.timer_label)

        state_heading = QLabel("CURRENT STATE")
        state_heading.setObjectName("sectionTitle")
        side_layout.addWidget(state_heading)

        self.state_badge = QLabel("UNKNOWN")
        self.state_badge.setObjectName("stateBadge")
        self.state_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side_layout.addWidget(self.state_badge)

        self.fps_label = QLabel("FPS: --")
        side_layout.addWidget(self.fps_label)

        self.ear_label = QLabel("Avg EAR: --  |  Blinks: 0")
        side_layout.addWidget(self.ear_label)

        disclaimer = QLabel(
            "Observable behaviour indicators only; not actual concentration "
            "measurement or medical diagnosis. No video is saved."
        )
        disclaimer.setObjectName("disclaimer")
        disclaimer.setWordWrap(True)
        side_layout.addStretch()
        side_layout.addWidget(disclaimer)
        content.addWidget(sidebar, stretch=1)
        main_layout.addLayout(content, stretch=1)

        # Detection status strip
        status_card = QFrame()
        status_card.setObjectName("card")
        status_layout = QHBoxLayout(status_card)
        status_layout.setContentsMargins(16, 10, 16, 10)
        self.face_lbl = QLabel("Face: --")
        self.eye_lbl = QLabel("Eyes: --")
        self.head_lbl = QLabel("Head: --")
        self.phone_lbl = QLabel("Phone: --")
        for lbl in (self.face_lbl, self.eye_lbl, self.head_lbl, self.phone_lbl):
            status_layout.addWidget(lbl)
        main_layout.addWidget(status_card)

        # Alert & Error banners
        self.alert_banner = QLabel("")
        self.alert_banner.setObjectName("alertBanner")
        self.alert_banner.setVisible(False)
        main_layout.addWidget(self.alert_banner)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setVisible(False)
        main_layout.addWidget(self.error_banner)

        # Control buttons
        controls = QHBoxLayout()
        self.start_btn = QPushButton("Start Session")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start_session)

        self.stop_btn = QPushButton("Stop Session")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_session)

        self.mute_btn = QPushButton("Mute Alerts" if not self._muted else "Unmute Alerts")
        self.mute_btn.clicked.connect(self.toggle_mute)

        controls.addWidget(self.start_btn)
        controls.addWidget(self.stop_btn)
        controls.addWidget(self.mute_btn)
        controls.addStretch()
        main_layout.addLayout(controls)

    def start_session(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.error_banner.setVisible(False)
        self.alert_banner.setVisible(False)
        self._worker = MonitoringWorker(self.config, self)
        self._worker.set_muted(self._muted)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.error_occurred.connect(self._show_error)
        self._worker.session_finished.connect(self._on_session_finished)
        self._worker.finished.connect(self._on_worker_finished)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._worker.start()

    def stop_session(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(5000)

    def toggle_mute(self) -> None:
        self._muted = not self._muted
        self.mute_btn.setText("Unmute Alerts" if self._muted else "Mute Alerts")
        if self._worker is not None:
            self._worker.set_muted(self._muted)

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = dialog.build_config(self.config)
            self._muted = not self.config.voice_alerts_enabled
            self.mute_btn.setText("Unmute Alerts" if self._muted else "Mute Alerts")
            if self._worker is not None:
                self._worker.set_muted(self._muted)
            try:
                self._repo.save_setting("camera_index", str(self.config.camera_index))
                self._repo.save_setting(
                    "ear_closed_threshold", str(self.config.ear_closed_threshold)
                )
                self._repo.save_setting(
                    "ear_open_threshold", str(self.config.ear_open_threshold)
                )
                self._repo.save_setting(
                    "drowsiness_closure_threshold",
                    str(self.config.drowsiness_closure_threshold),
                )
                self._repo.save_setting("yaw_threshold", str(self.config.yaw_threshold))
                self._repo.save_setting(
                    "phone_confidence_threshold",
                    str(self.config.phone_confidence_threshold),
                )
                self._repo.save_setting("alert_cooldown", str(self.config.alert_cooldown))
                self._repo.save_setting(
                    "voice_alerts_enabled", str(self.config.voice_alerts_enabled)
                )
            except DatabaseError as exc:
                self._show_error(f"Could not save settings: {exc}")

    def open_history(self) -> None:
        try:
            records = self._repo.list_sessions(limit=100)
        except DatabaseError as exc:
            self._show_error(f"Could not load session history: {exc}")
            records = []
        dialog = HistoryDialog(records, self.config.exports_dir, self)
        dialog.exec()

    def _on_frame(self, rgb_frame: np.ndarray) -> None:
        h, w, ch = rgb_frame.shape
        qimg = QImage(
            rgb_frame.data, w, h, ch * w, QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.preview_label.setPixmap(pixmap)

    def _on_metrics(self, snap: MonitoringSnapshot) -> None:
        self.timer_label.setText(format_duration(snap.elapsed_seconds))
        self.state_badge.setText(snap.behaviour_state)
        color = STATE_HEX_COLORS.get(snap.behaviour_state, "#A8B2C1")
        self.state_badge.setStyleSheet(
            f"font-size: 18px; font-weight: 700; padding: 6px 10px; "
            f"border-radius: 6px; background-color: #222B38; color: {color};"
        )
        self.fps_label.setText(f"FPS: {snap.fps:.1f}")
        ear_txt = f"{snap.ear_avg:.2f}" if snap.ear_avg is not None else "--"
        self.ear_label.setText(f"Avg EAR: {ear_txt}  |  Blinks: {snap.blink_count}")
        self.face_lbl.setText(f"Face: {snap.face_status}")
        self.eye_lbl.setText(f"Eyes: {snap.eye_state} ({snap.drowsiness_state})")
        self.head_lbl.setText(f"Head: {snap.head_direction} ({snap.distraction_state})")
        self.phone_lbl.setText(f"Phone: {snap.phone_state}")

        if snap.alert_message:
            self.alert_banner.setText(f"ALERT: {snap.alert_message}")
            self.alert_banner.setVisible(True)
        else:
            self.alert_banner.setVisible(False)

    def _show_error(self, message: str) -> None:
        self.error_banner.setText(f"Error: {message}")
        self.error_banner.setVisible(True)

    def _on_session_finished(self, record: SessionRecord) -> None:
        try:
            self._repo.save_session(record)
        except DatabaseError as exc:
            self._show_error(f"Could not save session to database: {exc}")

    def _on_worker_finished(self) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._worker = None

    def closeEvent(self, event: QCloseEvent) -> None:
        self.stop_session()
        event.accept()
