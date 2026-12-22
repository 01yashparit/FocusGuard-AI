import math
import unittest

from core.phone_detection_tracker import (
    PhoneDetectionTracker,
    PhoneTrackingState,
)


class PhoneDetectionTrackerTests(unittest.TestCase):
    def test_repeated_detection_and_duration(self) -> None:
        tracker = PhoneDetectionTracker(history_window=2.0, confirmation_ratio=0.6)

        r1 = tracker.update(True, timestamp=1.0)
        self.assertEqual(r1.state, PhoneTrackingState.PHONE_DETECTED)
        self.assertEqual(r1.detection_duration, 0.0)

        r2 = tracker.update(True, timestamp=1.5)
        self.assertEqual(r2.state, PhoneTrackingState.PHONE_DETECTED)
        self.assertAlmostEqual(r2.detection_duration, 0.5, places=6)

        # Single temporary false negative keeps PHONE_DETECTED (2/3 >= 0.6).
        r3 = tracker.update(False, timestamp=2.0)
        self.assertEqual(r3.state, PhoneTrackingState.PHONE_DETECTED)
        self.assertAlmostEqual(r3.detection_duration, 1.0, places=6)

        # Another negative drops ratio to 2/4 = 0.5 < 0.6 -> NOT_DETECTED.
        r4 = tracker.update(False, timestamp=2.5)
        self.assertEqual(r4.state, PhoneTrackingState.NOT_DETECTED)
        self.assertEqual(r4.detection_duration, 0.0)

    def test_unavailable_observation_and_invalid_timestamp(self) -> None:
        tracker = PhoneDetectionTracker(history_window=2.0, confirmation_ratio=0.6)
        tracker.update(True, timestamp=1.0)

        lost = tracker.update(None, timestamp=1.2)
        self.assertEqual(lost.state, PhoneTrackingState.UNKNOWN)
        self.assertEqual(lost.sample_count, 0)

        bad_ts = tracker.update(True, timestamp=math.nan)
        self.assertEqual(bad_ts.state, PhoneTrackingState.UNKNOWN)

        tracker.reset()
        self.assertEqual(tracker.state, PhoneTrackingState.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
