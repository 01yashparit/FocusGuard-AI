import math
import unittest

from detection.blink_detection import BlinkDetectionResult
from detection.drowsiness_detection import DrowsinessDetector, DrowsinessState
from detection.eye_tracking import EyeState


class DrowsinessDetectionTests(unittest.TestCase):
    def _make_detector(self) -> DrowsinessDetector:
        return DrowsinessDetector(
            drowsiness_closure_threshold=2.0,
            drowsiness_analysis_window=60.0,
            repeated_closure_threshold=2,
            recovery_confirmation_duration=0.5,
            max_blink_duration=0.50,
        )

    def test_normal_blink_and_short_closure_stay_normal(self) -> None:
        detector = self._make_detector()

        self.assertEqual(
            detector.update(EyeState.OPEN, ear=0.30, timestamp=0.0).state,
            DrowsinessState.NORMAL,
        )
        # Normal blink (0.20s).
        closed = detector.update(EyeState.CLOSED, ear=0.14, timestamp=1.0)
        self.assertEqual(closed.state, DrowsinessState.NORMAL)
        reopened = detector.update(EyeState.OPEN, ear=0.30, timestamp=1.2)
        self.assertEqual(reopened.state, DrowsinessState.NORMAL)
        self.assertEqual(reopened.prolonged_closure_count, 0)

        # Short closure (1.0s, > max_blink_duration but < drowsiness threshold).
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=2.0)
        during = detector.update(EyeState.CLOSED, ear=0.12, timestamp=2.9)
        self.assertEqual(during.state, DrowsinessState.NORMAL)
        self.assertAlmostEqual(during.current_closure_duration, 0.9, places=6)
        after = detector.update(EyeState.OPEN, ear=0.30, timestamp=3.0)
        self.assertEqual(after.state, DrowsinessState.NORMAL)
        self.assertEqual(after.prolonged_closure_count, 1)

    def test_prolonged_closure_and_recovery_confirmation(self) -> None:
        detector = self._make_detector()

        detector.update(EyeState.OPEN, ear=0.30, timestamp=0.0)
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=1.0)
        still_normal = detector.update(EyeState.CLOSED, ear=0.12, timestamp=2.9)
        self.assertEqual(still_normal.state, DrowsinessState.NORMAL)

        drowsy = detector.update(EyeState.CLOSED, ear=0.12, timestamp=3.0)
        self.assertEqual(drowsy.state, DrowsinessState.POSSIBLE_DROWSINESS)
        self.assertAlmostEqual(drowsy.current_closure_duration, 2.0, places=6)

        # Reopening eyes briefly (< 0.5s) does not immediately clear state.
        opening = detector.update(EyeState.OPEN, ear=0.30, timestamp=3.1)
        self.assertEqual(opening.state, DrowsinessState.POSSIBLE_DROWSINESS)
        still_waiting = detector.update(EyeState.OPEN, ear=0.30, timestamp=3.5)
        self.assertEqual(still_waiting.state, DrowsinessState.POSSIBLE_DROWSINESS)

        # Full recovery confirmation (0.5s continuous OPEN).
        recovered = detector.update(EyeState.OPEN, ear=0.30, timestamp=3.6)
        self.assertEqual(recovered.state, DrowsinessState.NORMAL)
        self.assertEqual(detector.get_drowsiness_state(), DrowsinessState.NORMAL)

    def test_repeated_prolonged_closures_and_window_expiry(self) -> None:
        detector = self._make_detector()

        # First prolonged closure (0.8s).
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=1.0)
        detector.update(EyeState.OPEN, ear=0.30, timestamp=1.8)

        # Second prolonged closure (0.9s).
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=5.0)
        r2 = detector.update(EyeState.OPEN, ear=0.30, timestamp=5.9)
        self.assertEqual(r2.prolonged_closure_count, 2)
        assert r2.average_prolonged_closure_duration is not None
        assert r2.max_prolonged_closure_duration is not None
        self.assertAlmostEqual(r2.average_prolonged_closure_duration, 0.85, places=6)
        self.assertAlmostEqual(r2.max_prolonged_closure_duration, 0.90, places=6)

        # Next closure while 2 events are still in the 60s window triggers POSSIBLE_DROWSINESS.
        third = detector.update(EyeState.CLOSED, ear=0.12, timestamp=10.0)
        self.assertEqual(third.state, DrowsinessState.POSSIBLE_DROWSINESS)
        detector.update(EyeState.OPEN, ear=0.30, timestamp=10.4)

        # Advance past 60s window so old events expire.
        expired = detector.update(EyeState.OPEN, ear=0.30, timestamp=70.0)
        self.assertEqual(expired.prolonged_closure_count, 0)
        self.assertIsNone(expired.average_prolonged_closure_duration)
        self.assertIsNone(expired.max_prolonged_closure_duration)

    def test_missing_face_and_invalid_ear_return_unknown(self) -> None:
        detector = self._make_detector()

        detector.update(EyeState.OPEN, ear=0.30, timestamp=0.0)
        lost = detector.update(EyeState.UNKNOWN, ear=None, timestamp=1.0)
        self.assertEqual(lost.state, DrowsinessState.UNKNOWN)
        self.assertEqual(lost.current_closure_duration, 0.0)

        invalid_ear = detector.update(EyeState.OPEN, ear=math.nan, timestamp=2.0)
        self.assertEqual(invalid_ear.state, DrowsinessState.UNKNOWN)

        inf_ear = detector.update(EyeState.CLOSED, ear=math.inf, timestamp=3.0)
        self.assertEqual(inf_ear.state, DrowsinessState.UNKNOWN)

    def test_irregular_timestamps_and_detection_noise(self) -> None:
        detector = self._make_detector()

        detector.update(EyeState.CLOSED, ear=0.12, timestamp=5.0)
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=7.2)
        self.assertEqual(
            detector.get_drowsiness_state(), DrowsinessState.POSSIBLE_DROWSINESS
        )

        # Backwards timestamp clamps cleanly without negative duration.
        clamped = detector.update(EyeState.CLOSED, ear=0.12, timestamp=4.0)
        self.assertGreaterEqual(clamped.current_closure_duration, 0.0)

        # Brief 1-frame open flicker followed by close does not clear POSSIBLE_DROWSINESS.
        detector.update(EyeState.OPEN, ear=0.28, timestamp=7.3)
        flicker_back = detector.update(EyeState.CLOSED, ear=0.12, timestamp=7.4)
        self.assertEqual(flicker_back.state, DrowsinessState.POSSIBLE_DROWSINESS)

        # Non-finite timestamp safely returns UNKNOWN.
        bad_ts = detector.update(EyeState.OPEN, ear=0.30, timestamp=math.nan)
        self.assertEqual(bad_ts.state, DrowsinessState.UNKNOWN)

    def test_blink_pattern_analysis_and_reset(self) -> None:
        detector = self._make_detector()

        blink_res = BlinkDetectionResult(
            blink_count=5,
            blink_detected=True,
            last_blink_duration=0.40,
            average_blink_duration=0.38,
            current_closure_duration=0.0,
            is_prolonged_closure=False,
        )
        analysis = detector.analyze_blink_pattern(blink_res)
        self.assertTrue(analysis.is_supporting_evidence)
        self.assertEqual(analysis.blink_count, 5)

        detector.update(EyeState.CLOSED, ear=0.12, timestamp=0.0)
        detector.update(EyeState.CLOSED, ear=0.12, timestamp=2.5)
        self.assertEqual(
            detector.get_drowsiness_state(), DrowsinessState.POSSIBLE_DROWSINESS
        )

        detector.reset()
        self.assertEqual(detector.get_drowsiness_state(), DrowsinessState.UNKNOWN)
        self.assertEqual(detector.calculate_closure_duration(3.0), 0.0)


if __name__ == "__main__":
    unittest.main()
