from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from detection.face_detection import (
    DetectionStatus,
    FaceDetection,
    FaceDetectionModelError,
)


class _FakeLandmarker:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.timestamps: list[int] = []
        self.closed = False

    def detect_for_video(self, _image: object, timestamp_ms: int) -> object:
        self.timestamps.append(timestamp_ms)
        if not self.responses:
            return SimpleNamespace(face_landmarks=[])
        next_item = self.responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item

    def close(self) -> None:
        self.closed = True


def _make_raw_landmarks(count: int = 478) -> list[SimpleNamespace]:
    return [SimpleNamespace(x=0.25, y=0.5, z=-0.01) for _ in range(count)]


class FaceDetectionTests(unittest.TestCase):
    MODEL_PATH = str(Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task")

    def test_missing_model_file_raises_model_error(self) -> None:
        detector = FaceDetection(model_path="models/does_not_exist.task")
        with self.assertRaises(FaceDetectionModelError):
            detector.initialize()
        self.assertEqual(detector.status, DetectionStatus.MODEL_ERROR)
        self.assertFalse(detector.is_face_detected())

    def test_detect_face_and_no_face_clears_stale_landmarks(self) -> None:
        fake_landmarker = _FakeLandmarker(
            [
                SimpleNamespace(face_landmarks=[_make_raw_landmarks(478)]),
                SimpleNamespace(face_landmarks=[]),
            ]
        )
        detector = FaceDetection(
            model_path=self.MODEL_PATH,
            landmarker_factory=lambda _self: fake_landmarker,
        )
        detector.initialize()

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        first = detector.detect_face(frame, timestamp_ms=100)
        self.assertTrue(first.face_detected)
        self.assertEqual(first.status, DetectionStatus.FACE_DETECTED)
        self.assertEqual(len(first.landmarks), 478)
        self.assertTrue(detector.is_face_detected())
        self.assertEqual(len(detector.get_landmarks()), 478)

        second = detector.detect_face(frame, timestamp_ms=100)
        self.assertFalse(second.face_detected)
        self.assertEqual(second.status, DetectionStatus.NO_FACE_DETECTED)
        self.assertEqual(second.landmarks, ())
        self.assertFalse(detector.is_face_detected())
        self.assertEqual(detector.get_landmarks(), ())
        self.assertEqual(fake_landmarker.timestamps, [100, 101])

        detector.close()
        self.assertTrue(fake_landmarker.closed)
        detector.close()

    def test_inference_error_returns_model_error_without_crashing(self) -> None:
        fake_landmarker = _FakeLandmarker([RuntimeError("mock inference failure")])
        detector = FaceDetection(
            model_path=self.MODEL_PATH,
            landmarker_factory=lambda _self: fake_landmarker,
        )
        detector.initialize()

        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        result = detector.detect_face(frame, timestamp_ms=50)
        self.assertFalse(result.face_detected)
        self.assertEqual(result.status, DetectionStatus.MODEL_ERROR)
        self.assertIsNotNone(result.error_message)
        self.assertEqual(detector.get_landmarks(), ())


if __name__ == "__main__":
    unittest.main()
