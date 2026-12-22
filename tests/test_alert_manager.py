import threading
import time
import unittest

from core.alert_manager import ALERT_MESSAGES, AlertManager
from core.behaviour_engine import BehaviourState


class AlertManagerTests(unittest.TestCase):
    def test_cooldown_and_unknown_suppression(self) -> None:
        spoken: list[str] = []
        visuals: list[tuple[BehaviourState, str]] = []
        manager = AlertManager(
            cooldown=10.0,
            voice_enabled=True,
            speaker=spoken.append,
            visual_callback=lambda s, m: visuals.append((s, m)),
        )

        # UNKNOWN and FOCUSED do not trigger alerts.
        self.assertIsNone(manager.trigger_alert(BehaviourState.UNKNOWN, timestamp=0.0))
        self.assertIsNone(manager.trigger_alert(BehaviourState.FOCUSED, timestamp=0.5))

        first = manager.trigger_alert(BehaviourState.DISTRACTED, timestamp=1.0)
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.message, ALERT_MESSAGES[BehaviourState.DISTRACTED])
        self.assertTrue(first.voice_played)

        # Duplicate within cooldown is suppressed.
        self.assertIsNone(manager.trigger_alert(BehaviourState.DISTRACTED, timestamp=5.0))

        # After cooldown elapses, alert fires again.
        second = manager.trigger_alert(BehaviourState.DISTRACTED, timestamp=11.0)
        self.assertIsNotNone(second)
        time.sleep(0.05)
        self.assertEqual(len(visuals), 2)
        self.assertEqual(len(spoken), 2)

    def test_mute_keeps_visual_alerts_independent(self) -> None:
        spoken: list[str] = []
        visuals: list[tuple[BehaviourState, str]] = []
        manager = AlertManager(
            cooldown=5.0,
            voice_enabled=True,
            speaker=spoken.append,
            visual_callback=lambda s, m: visuals.append((s, m)),
        )
        manager.set_muted(True)

        event = manager.trigger_alert(BehaviourState.PHONE_DETECTED, timestamp=1.0)
        self.assertIsNotNone(event)
        assert event is not None
        self.assertFalse(event.voice_played)
        self.assertEqual(len(visuals), 1)
        self.assertEqual(len(spoken), 0)

    def test_overlapping_speech_prevented_and_reset(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def slow_speaker(_msg: str) -> None:
            started.set()
            release.wait(timeout=1.0)

        manager = AlertManager(cooldown=0.0, voice_enabled=True, speaker=slow_speaker)
        self.assertTrue(manager.play_voice_alert("First alert"))
        self.assertTrue(started.wait(timeout=1.0))
        self.assertFalse(manager.play_voice_alert("Second alert"))
        release.set()

        manager.trigger_alert(BehaviourState.AWAY, timestamp=1.0)
        manager.reset()
        self.assertIsNone(manager.current_alert)


if __name__ == "__main__":
    unittest.main()
