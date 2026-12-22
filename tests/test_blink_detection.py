import math
import unittest

from detection.blink_detection import BlinkDetector
from detection.eye_tracking import EyeState


class BlinkDetectionTests(unittest.TestCase):
    def test_valid_blinks_and_average_duration(self) -> None:
        detector = BlinkDetector(min_blink_duration=0.08, max_blink_duration=0.50)

        r1 = detector.update(EyeState.OPEN, timestamp=1.00)
        self.assertFalse(r1.blink_detected)
        self.assertEqual(r1.blink_count, 0)

        r2 = detector.update(EyeState.CLOSED, timestamp=1.10)
        self.assertEqual(r2.current_closure_duration, 0.0)

        r3 = detector.update(EyeState.CLOSED, timestamp=1.20)
        self.assertAlmostEqual(r3.current_closure_duration, 0.10, places=6)
        self.assertFalse(r3.is_prolonged_closure)

        r4 = detector.update(EyeState.OPEN, timestamp=1.25)
        self.assertTrue(r4.blink_detected)
        self.assertEqual(r4.blink_count, 1)
        assert r4.last_blink_duration is not None
        assert r4.average_blink_duration is not None
        self.assertAlmostEqual(r4.last_blink_duration, 0.15, places=6)
        self.assertAlmostEqual(r4.average_blink_duration, 0.15, places=6)
        self.assertEqual(r4.current_closure_duration, 0.0)

        # Second valid blink (0.25s).
        detector.update(EyeState.CLOSED, timestamp=2.00)
        r5 = detector.update(EyeState.OPEN, timestamp=2.25)
        self.assertTrue(r5.blink_detected)
        self.assertEqual(r5.blink_count, 2)
        assert r5.average_blink_duration is not None
        self.assertAlmostEqual(r5.average_blink_duration, 0.20, places=6)

    def test_ignores_too_short_and_prolonged_closures(self) -> None:
        detector = BlinkDetector(min_blink_duration=0.08, max_blink_duration=0.50)

        # Too short (0.04s).
        detector.update(EyeState.OPEN, timestamp=0.00)
        detector.update(EyeState.CLOSED, timestamp=0.10)
        short_open = detector.update(EyeState.OPEN, timestamp=0.14)
        self.assertFalse(short_open.blink_detected)
        self.assertEqual(short_open.blink_count, 0)

        # Prolonged closure (0.70s).
        detector.update(EyeState.CLOSED, timestamp=1.00)
        during = detector.update(EyeState.CLOSED, timestamp=1.65)
        self.assertTrue(during.is_prolonged_closure)
        self.assertAlmostEqual(during.current_closure_duration, 0.65, places=6)

        after = detector.update(EyeState.OPEN, timestamp=1.70)
        self.assertFalse(after.blink_detected)
        self.assertEqual(after.blink_count, 0)

    def test_missing_face_resets_closure_without_false_blink(self) -> None:
        detector = BlinkDetector(min_blink_duration=0.08, max_blink_duration=0.50)

        detector.update(EyeState.OPEN, timestamp=0.00)
        detector.update(EyeState.CLOSED, timestamp=0.10)
        lost = detector.update(EyeState.UNKNOWN, timestamp=0.20)
        self.assertEqual(lost.current_closure_duration, 0.0)

        reappeared = detector.update(EyeState.OPEN, timestamp=0.25)
        self.assertFalse(reappeared.blink_detected)
        self.assertEqual(reappeared.blink_count, 0)

    def test_irregular_and_non_finite_timestamps(self) -> None:
        detector = BlinkDetector(min_blink_duration=0.08, max_blink_duration=0.50)

        detector.update(EyeState.OPEN, timestamp=5.00)
        detector.update(EyeState.CLOSED, timestamp=5.10)
        # Backwards timestamp is clamped to last timestamp (5.10), no negative duration.
        clamped = detector.update(EyeState.CLOSED, timestamp=4.00)
        self.assertGreaterEqual(clamped.current_closure_duration, 0.0)

        # Non-finite timestamp is ignored safely.
        bad = detector.update(EyeState.OPEN, timestamp=math.nan)
        self.assertFalse(bad.blink_detected)
        self.assertEqual(bad.blink_count, 0)


if __name__ == "__main__":
    unittest.main()
