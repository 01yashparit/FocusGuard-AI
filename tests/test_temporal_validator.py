import math
import unittest

from core.temporal_validator import TemporalValidator


class TemporalValidatorTests(unittest.TestCase):
    def test_confirmation_and_recovery_durations(self) -> None:
        v = TemporalValidator[str](
            initial_state="UNKNOWN",
            normal_state="FOCUSED",
            unknown_state="UNKNOWN",
            confirmation_duration=1.0,
            recovery_duration=1.5,
        )

        # Single frame does not switch state.
        r1 = v.update("DISTRACTED", timestamp=0.0)
        self.assertEqual(r1.state, "UNKNOWN")
        self.assertEqual(r1.pending_state, "DISTRACTED")

        # After 0.9s still pending.
        r2 = v.update("DISTRACTED", timestamp=0.9)
        self.assertEqual(r2.state, "UNKNOWN")

        # At 1.0s confirmed.
        r3 = v.update("DISTRACTED", timestamp=1.0)
        self.assertEqual(r3.state, "DISTRACTED")
        self.assertEqual(r3.since, 1.0)

        # Recovery to FOCUSED requires 1.5s.
        r4 = v.update("FOCUSED", timestamp=2.0)
        self.assertEqual(r4.state, "DISTRACTED")
        r5 = v.update("FOCUSED", timestamp=3.4)
        self.assertEqual(r5.state, "DISTRACTED")
        r6 = v.update("FOCUSED", timestamp=3.5)
        self.assertEqual(r6.state, "FOCUSED")

    def test_invalid_timestamp_and_reset(self) -> None:
        v = TemporalValidator[str](
            initial_state="UNKNOWN",
            normal_state="FOCUSED",
            unknown_state="UNKNOWN",
            confirmation_duration=0.0,
            recovery_duration=0.0,
        )
        self.assertEqual(v.update("FOCUSED", timestamp=1.0).state, "FOCUSED")
        self.assertEqual(v.update("FOCUSED", timestamp=math.nan).state, "UNKNOWN")

        v.update("AWAY", timestamp=2.0)
        v.reset()
        self.assertEqual(v.current_state, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
