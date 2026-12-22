import math
import unittest

from detection.distraction_detection import (
    DistractionDetector,
    DistractionState,
)
from detection.head_pose import HeadDirection


class DistractionDetectionTests(unittest.TestCase):
    def _make_detector(self) -> DistractionDetector:
        return DistractionDetector(
            distraction_duration_threshold=5.0,
            distraction_recovery_duration=1.0,
        )

    def test_brief_head_movement_stays_normal(self) -> None:
        detector = self._make_detector()

        self.assertEqual(
            detector.update(HeadDirection.FORWARD, timestamp=0.0).state,
            DistractionState.NORMAL,
        )
        away = detector.update(HeadDirection.LOOKING_LEFT, timestamp=1.0)
        self.assertEqual(away.state, DistractionState.NORMAL)
        still_normal = detector.update(HeadDirection.LOOKING_LEFT, timestamp=3.5)
        self.assertEqual(still_normal.state, DistractionState.NORMAL)
        self.assertAlmostEqual(still_normal.looking_away_duration, 2.5, places=6)

        back = detector.update(HeadDirection.FORWARD, timestamp=4.0)
        self.assertEqual(back.state, DistractionState.NORMAL)
        self.assertEqual(back.looking_away_duration, 0.0)

    def test_sustained_looking_away_and_recovery(self) -> None:
        detector = self._make_detector()

        detector.update(HeadDirection.FORWARD, timestamp=0.0)
        detector.update(HeadDirection.LOOKING_RIGHT, timestamp=1.0)
        before = detector.update(HeadDirection.LOOKING_RIGHT, timestamp=5.9)
        self.assertEqual(before.state, DistractionState.NORMAL)

        distracted = detector.update(HeadDirection.LOOKING_RIGHT, timestamp=6.0)
        self.assertEqual(distracted.state, DistractionState.DISTRACTED)
        self.assertAlmostEqual(distracted.looking_away_duration, 5.0, places=6)

        # Brief return to forward (< 1.0s) awaits recovery confirmation.
        waiting = detector.update(HeadDirection.FORWARD, timestamp=6.5)
        self.assertEqual(waiting.state, DistractionState.DISTRACTED)

        recovered = detector.update(HeadDirection.FORWARD, timestamp=7.5)
        self.assertEqual(recovered.state, DistractionState.NORMAL)

    def test_unknown_and_irregular_timestamps(self) -> None:
        detector = self._make_detector()

        detector.update(HeadDirection.LOOKING_DOWN, timestamp=2.0)
        lost = detector.update(HeadDirection.UNKNOWN, timestamp=3.0)
        self.assertEqual(lost.state, DistractionState.UNKNOWN)
        self.assertEqual(lost.looking_away_duration, 0.0)

        # Backwards timestamp clamps cleanly without negative duration.
        detector.update(HeadDirection.LOOKING_UP, timestamp=5.0)
        clamped = detector.update(HeadDirection.LOOKING_UP, timestamp=3.0)
        self.assertGreaterEqual(clamped.looking_away_duration, 0.0)

        # Non-finite timestamp safely returns UNKNOWN.
        bad_ts = detector.update(HeadDirection.FORWARD, timestamp=math.nan)
        self.assertEqual(bad_ts.state, DistractionState.UNKNOWN)

        detector.reset()
        self.assertEqual(detector.state, DistractionState.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
