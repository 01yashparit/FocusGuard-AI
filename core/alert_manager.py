"""Visual notifications and non-blocking offline voice alerts."""

from collections.abc import Callable
from dataclasses import dataclass
import math
import threading
import time

from config import ALERT_COOLDOWN, VOICE_ALERTS_ENABLED
from core.behaviour_engine import BehaviourState

ALERT_MESSAGES: dict[BehaviourState, str] = {
    BehaviourState.DISTRACTED: "Please return to your studies.",
    BehaviourState.POSSIBLE_DROWSINESS: "You seem tired. Consider taking a short break.",
    BehaviourState.PHONE_DETECTED: "A mobile phone has been detected.",
    BehaviourState.AWAY: "You appear to be away from your desk.",
}


@dataclass(frozen=True)
class AlertEvent:
    """Record of a triggered alert."""

    state: BehaviourState
    message: str
    timestamp: float
    voice_played: bool


def _default_speak(message: str) -> None:
    """Speak text offline using pyttsx3 (falls back safely if unavailable)."""
    import pyttsx3

    engine = pyttsx3.init()
    try:
        engine.say(message)
        engine.runAndWait()
    finally:
        engine.stop()


class AlertManager:
    """Manage cooldown-gated visual alerts and optional non-blocking TTS."""

    def __init__(
        self,
        cooldown: float = ALERT_COOLDOWN,
        voice_enabled: bool = VOICE_ALERTS_ENABLED,
        *,
        speaker: Callable[[str], None] | None = None,
        visual_callback: Callable[[BehaviourState, str], None] | None = None,
    ) -> None:
        if cooldown < 0.0:
            raise ValueError("cooldown must be non-negative")

        self.cooldown = cooldown
        self._muted = not voice_enabled
        self._speaker = speaker or _default_speak
        self._visual_callback = visual_callback

        self._last_alert_times: dict[BehaviourState, float] = {}
        self._current_alert: AlertEvent | None = None
        self._speech_lock = threading.Lock()
        self._is_speaking = False

    @property
    def muted(self) -> bool:
        """Whether voice alerts are currently muted."""
        return self._muted

    @property
    def current_alert(self) -> AlertEvent | None:
        """Most recent visual alert event, if any."""
        return self._current_alert

    def set_muted(self, muted: bool) -> None:
        """Enable or disable voice alerts without affecting visual alerts."""
        self._muted = bool(muted)

    def trigger_alert(
        self,
        state: BehaviourState,
        *,
        timestamp: float | None = None,
    ) -> AlertEvent | None:
        """Trigger visual and optional voice alert if state is alertable and off cooldown."""
        message = ALERT_MESSAGES.get(state)
        if message is None:
            if state == BehaviourState.FOCUSED:
                self._current_alert = None
            return None

        now = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(now):
            return None

        last_time = self._last_alert_times.get(state)
        if last_time is not None and (now - last_time) < self.cooldown:
            return None

        self._last_alert_times[state] = now
        self.show_visual_alert(state, message)
        voice_played = False
        if not self._muted:
            voice_played = self.play_voice_alert(message)

        event = AlertEvent(
            state=state,
            message=message,
            timestamp=now,
            voice_played=voice_played,
        )
        self._current_alert = event
        return event

    def show_visual_alert(self, state: BehaviourState, message: str) -> None:
        """Record/dispatch a visual alert independently of voice settings."""
        if self._visual_callback is not None:
            self._visual_callback(state, message)

    def play_voice_alert(self, message: str) -> bool:
        """Start non-blocking offline TTS if not muted and not already speaking."""
        if self._muted or not message.strip():
            return False

        with self._speech_lock:
            if self._is_speaking:
                return False
            self._is_speaking = True

        def _worker() -> None:
            try:
                self._speaker(message)
            except Exception:
                pass
            finally:
                with self._speech_lock:
                    self._is_speaking = False

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        return True

    def reset(self) -> None:
        """Clear cooldown history and active visual alert."""
        self._last_alert_times.clear()
        self._current_alert = None
