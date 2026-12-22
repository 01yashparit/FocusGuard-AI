import math
import unittest

from core.behaviour_engine import BehaviourEngine, BehaviourState
from core.observation import build_observation
from core.phone_detection_tracker import PhoneTrackingState
from detection.distraction_detection import DistractionState
from detection.drowsiness_detection import DrowsinessState
from detection.eye_tracking import EyeState
from detection.head_pose import HeadDirection


class BehaviourEngineTests(unittest.TestCase):
    def test_each_behaviour_state_and_priority(self) -> None:
        engine = BehaviourEngine(confirmation_duration=0.0, recovery_duration=0.0)

        focused_obs = build_observation(
            timestamp=1.0,
            face_present=True,
            ear=0.30,
            eye_state=EyeState.OPEN,
            drowsiness_state=DrowsinessState.NORMAL,
            head_direction=HeadDirection.FORWARD,
            distraction_state=DistractionState.NORMAL,
            phone_state=PhoneTrackingState.NOT_DETECTED,
        )
        self.assertEqual(engine.update(focused_obs).state, BehaviourState.FOCUSED)

        distracted_obs = build_observation(
            timestamp=2.0,
            face_present=True,
            ear=0.30,
            eye_state=EyeState.OPEN,
            drowsiness_state=DrowsinessState.NORMAL,
            head_direction=HeadDirection.LOOKING_LEFT,
            distraction_state=DistractionState.DISTRACTED,
            phone_state=PhoneTrackingState.NOT_DETECTED,
        )
        self.assertEqual(engine.update(distracted_obs).state, BehaviourState.DISTRACTED)

        # Drowsiness outranks distracted, while preserving both active signals.
        drowsy_obs = build_observation(
            timestamp=3.0,
            face_present=True,
            ear=0.14,
            eye_state=EyeState.CLOSED,
            drowsiness_state=DrowsinessState.POSSIBLE_DROWSINESS,
            head_direction=HeadDirection.LOOKING_DOWN,
            distraction_state=DistractionState.DISTRACTED,
            phone_state=PhoneTrackingState.NOT_DETECTED,
        )
        res_drowsy = engine.update(drowsy_obs)
        self.assertEqual(res_drowsy.state, BehaviourState.POSSIBLE_DROWSINESS)
        self.assertEqual(
            res_drowsy.active_signals,
            (BehaviourState.POSSIBLE_DROWSINESS, BehaviourState.DISTRACTED),
        )

        # Phone outranks drowsiness.
        phone_obs = build_observation(
            timestamp=4.0,
            face_present=True,
            ear=0.14,
            eye_state=EyeState.CLOSED,
            drowsiness_state=DrowsinessState.POSSIBLE_DROWSINESS,
            head_direction=HeadDirection.FORWARD,
            distraction_state=DistractionState.NORMAL,
            phone_state=PhoneTrackingState.PHONE_DETECTED,
            phone_confidence=0.82,
        )
        res_phone = engine.update(phone_obs)
        self.assertEqual(res_phone.state, BehaviourState.PHONE_DETECTED)
        self.assertIn(BehaviourState.POSSIBLE_DROWSINESS, res_phone.active_signals)

        # Away outranks phone.
        away_obs = build_observation(
            timestamp=5.0,
            face_present=False,
            phone_state=PhoneTrackingState.PHONE_DETECTED,
        )
        res_away = engine.update(away_obs)
        self.assertEqual(res_away.state, BehaviourState.AWAY)
        self.assertIn(BehaviourState.PHONE_DETECTED, res_away.active_signals)

    def test_unknown_and_invalid_observations(self) -> None:
        engine = BehaviourEngine(confirmation_duration=0.0, recovery_duration=0.0)

        insufficient = build_observation(
            timestamp=1.0,
            face_present=True,
            ear=None,
            eye_state=EyeState.UNKNOWN,
            drowsiness_state=DrowsinessState.UNKNOWN,
            distraction_state=DistractionState.UNKNOWN,
        )
        self.assertEqual(engine.update(insufficient).state, BehaviourState.UNKNOWN)

        invalid_ts = build_observation(
            timestamp=math.nan,
            face_present=True,
            ear=0.30,
            eye_state=EyeState.OPEN,
            drowsiness_state=DrowsinessState.NORMAL,
            distraction_state=DistractionState.NORMAL,
        )
        self.assertEqual(engine.update(invalid_ts).state, BehaviourState.UNKNOWN)

        engine.reset()
        self.assertEqual(engine.get_current_state(), BehaviourState.UNKNOWN)

    def test_temporal_confirmation_prevents_flicker(self) -> None:
        engine = BehaviourEngine(confirmation_duration=1.0, recovery_duration=1.0)
        away = build_observation(timestamp=0.0, face_present=False)
        self.assertEqual(engine.update(away, timestamp=0.0).state, BehaviourState.UNKNOWN)
        self.assertEqual(engine.update(away, timestamp=0.5).state, BehaviourState.UNKNOWN)
        self.assertEqual(engine.update(away, timestamp=1.0).state, BehaviourState.AWAY)


if __name__ == "__main__":
    unittest.main()
