"""Dark-theme styling and lightweight UI widgets following Design.md."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

DARK_THEME_QSS = """
QMainWindow, QDialog, QWidget#root {
    background-color: #10141C;
    color: #F3F6FA;
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: 14px;
}
QFrame#card {
    background-color: #191F2A;
    border: 1px solid #303B4A;
    border-radius: 10px;
}
QLabel#title {
    font-size: 22px;
    font-weight: 600;
    color: #F3F6FA;
}
QLabel#sectionTitle {
    font-size: 13px;
    font-weight: 600;
    color: #A8B2C1;
}
QLabel#metric {
    font-size: 26px;
    font-weight: 700;
    color: #F3F6FA;
}
QLabel#stateBadge {
    font-size: 18px;
    font-weight: 700;
    padding: 6px 10px;
    border-radius: 6px;
    background-color: #222B38;
    color: #55B7A8;
}
QLabel#alertBanner {
    font-size: 13px;
    font-weight: 600;
    padding: 8px 12px;
    border-radius: 6px;
    background-color: #2E2228;
    border: 1px solid #E46D72;
    color: #F3F6FA;
}
QLabel#errorBanner {
    font-size: 13px;
    padding: 8px 12px;
    border-radius: 6px;
    background-color: #362024;
    border: 1px solid #E46D72;
    color: #F3F6FA;
}
QLabel#preview {
    background-color: #10141C;
    border: 1px solid #303B4A;
    border-radius: 8px;
    color: #A8B2C1;
}
QLabel#disclaimer {
    font-size: 11px;
    color: #A8B2C1;
}
QPushButton {
    background-color: #222B38;
    color: #F3F6FA;
    border: 1px solid #303B4A;
    border-radius: 6px;
    padding: 8px 14px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2A3546;
}
QPushButton:disabled {
    color: #6B7789;
    background-color: #191F2A;
}
QPushButton#primary {
    background-color: #55B7A8;
    color: #10141C;
    border: none;
}
QPushButton#primary:hover {
    background-color: #66C7B8;
}
QPushButton#danger {
    background-color: #E46D72;
    color: #10141C;
    border: none;
}
QTableWidget {
    background-color: #191F2A;
    color: #F3F6FA;
    gridline-color: #303B4A;
    border: 1px solid #303B4A;
    border-radius: 6px;
}
QHeaderView::section {
    background-color: #222B38;
    color: #F3F6FA;
    border: 1px solid #303B4A;
    padding: 4px;
    font-weight: 600;
}
QDoubleSpinBox, QSpinBox {
    background-color: #222B38;
    color: #F3F6FA;
    border: 1px solid #303B4A;
    border-radius: 4px;
    padding: 4px;
}
"""

STATE_HEX_COLORS: dict[str, str] = {
    "FOCUSED": "#55B7A8",
    "DISTRACTED": "#E6B65C",
    "POSSIBLE_DROWSINESS": "#E6B65C",
    "PHONE_DETECTED": "#E46D72",
    "AWAY": "#E46D72",
    "UNKNOWN": "#A8B2C1",
}


class StateBarChartWidget(QWidget):
    """Lightweight horizontal bar chart displaying state durations in seconds."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, float, str]] = []
        self.setMinimumHeight(150)

    def set_data(self, items: list[tuple[str, float, str]]) -> None:
        """Update bars using (label, value_seconds, hex_color) tuples."""
        self._items = list(items)
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#191F2A"))

        if not self._items:
            painter.setPen(QColor("#A8B2C1"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "No session data yet.",
            )
            return

        max_val = max((val for _, val, _ in self._items), default=0.0)
        max_val = max(max_val, 1.0)
        row_h = max(22, (self.height() - 16) // len(self._items))
        label_w = 135
        value_w = 60
        bar_area_w = max(40, self.width() - label_w - value_w - 24)

        for idx, (label, value, color_hex) in enumerate(self._items):
            y = 8 + idx * row_h
            painter.setPen(QColor("#F3F6FA"))
            painter.drawText(8, y + row_h // 2 + 4, label)

            bar_w = int((value / max_val) * bar_area_w)
            painter.fillRect(
                label_w,
                y + 4,
                bar_area_w,
                row_h - 8,
                QColor("#222B38"),
            )
            painter.fillRect(
                label_w,
                y + 4,
                bar_w,
                row_h - 8,
                QColor(color_hex),
            )
            painter.setPen(QColor("#A8B2C1"))
            painter.drawText(
                label_w + bar_area_w + 8,
                y + row_h // 2 + 4,
                f"{value:.1f}s",
            )
