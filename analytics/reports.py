"""Analytics calculations and CSV export for FocusGuard AI sessions."""

from collections.abc import Sequence
import csv
from dataclasses import dataclass
from pathlib import Path

from database.session_repository import SessionRecord


def calculate_focus_estimate(record: SessionRecord) -> float | None:
    """Calculate operational focus-time estimate (%) from observable states.

    Formula: Focused Time / Valid Monitored Time * 100
    (Excludes UNKNOWN time. Represents observable behaviour, not actual concentration.)
    """
    valid_monitored = (
        record.focused_duration
        + record.distracted_duration
        + record.drowsiness_duration
        + record.phone_duration
        + record.away_duration
    )
    if valid_monitored <= 0.0:
        return None
    return (record.focused_duration / valid_monitored) * 100.0


def format_duration(seconds: float) -> str:
    """Format duration in seconds as HH:MM:SS."""
    total_sec = max(0, int(round(seconds)))
    hours, rem = divmod(total_sec, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class AnalyticsSummary:
    """Aggregated summary across one or more sessions."""

    session_count: int
    total_duration: float
    focused_duration: float
    distracted_duration: float
    drowsiness_duration: float
    phone_duration: float
    away_duration: float
    unknown_duration: float
    total_blinks: int
    total_alerts: int
    focus_estimate_pct: float | None


def summarize_sessions(records: Sequence[SessionRecord]) -> AnalyticsSummary:
    """Aggregate state durations, events, and focus estimate across sessions."""
    focused = sum(r.focused_duration for r in records)
    distracted = sum(r.distracted_duration for r in records)
    drowsiness = sum(r.drowsiness_duration for r in records)
    phone = sum(r.phone_duration for r in records)
    away = sum(r.away_duration for r in records)
    unknown = sum(r.unknown_duration for r in records)
    total = focused + distracted + drowsiness + phone + away + unknown
    valid = focused + distracted + drowsiness + phone + away
    focus_pct = (focused / valid) * 100.0 if valid > 0.0 else None

    return AnalyticsSummary(
        session_count=len(records),
        total_duration=total,
        focused_duration=focused,
        distracted_duration=distracted,
        drowsiness_duration=drowsiness,
        phone_duration=phone,
        away_duration=away,
        unknown_duration=unknown,
        total_blinks=sum(r.blink_count for r in records),
        total_alerts=sum(r.alert_count for r in records),
        focus_estimate_pct=focus_pct,
    )


def export_sessions_csv(
    records: Sequence[SessionRecord],
    output_path: str | Path,
) -> Path:
    """Export session summaries to a local CSV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "started_at",
        "ended_at",
        "total_duration_s",
        "focused_duration_s",
        "distracted_duration_s",
        "drowsiness_duration_s",
        "phone_duration_s",
        "away_duration_s",
        "unknown_duration_s",
        "blink_count",
        "distraction_events",
        "drowsiness_events",
        "phone_events",
        "away_events",
        "alert_count",
        "focus_estimate_pct",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "id": r.id,
                    "started_at": r.started_at,
                    "ended_at": r.ended_at or "",
                    "total_duration_s": round(r.total_duration, 2),
                    "focused_duration_s": round(r.focused_duration, 2),
                    "distracted_duration_s": round(r.distracted_duration, 2),
                    "drowsiness_duration_s": round(r.drowsiness_duration, 2),
                    "phone_duration_s": round(r.phone_duration, 2),
                    "away_duration_s": round(r.away_duration, 2),
                    "unknown_duration_s": round(r.unknown_duration, 2),
                    "blink_count": r.blink_count,
                    "distraction_events": r.distraction_events,
                    "drowsiness_events": r.drowsiness_events,
                    "phone_events": r.phone_events,
                    "away_events": r.away_events,
                    "alert_count": r.alert_count,
                    "focus_estimate_pct": (
                        round(r.focus_estimate_pct, 1)
                        if r.focus_estimate_pct is not None
                        else ""
                    ),
                }
            )
    return path
