import unittest
from unittest.mock import patch

import numpy as np

import main
from config import AppConfig
from detection.face_detection import (
    DetectionStatus,
    FaceDetectionModelError,
    FaceDetectionResult,
)
from detection.phone_detection import PhoneDetectionResult
from services.camera_service import CameraError


class FakeCamera:
    instances: list["FakeCamera"] = []

    def __init__(self, **_: object) -> None:
        self.frames = [np.zeros((4, 6, 3), dtype=np.uint8)]
        self.started = False
        self.stopped = False
        self.__class__.instances.append(self)

    def start(self) -> None:
        self.started = True

    def read_frame(self) -> np.ndarray:
        if not self.frames:
            raise CameraError("test capture failure")
        return self.frames.pop()

    def stop(self) -> None:
        self.stopped = True


class FakeFaceDetection:
    instances: list["FakeFaceDetection"] = []
    init_error: Exception | None = None

    def __init__(self, **_: object) -> None:
        self.initialized = False
        self.closed = False
        self.__class__.instances.append(self)

    def initialize(self) -> None:
        if self.__class__.init_error is not None:
            raise self.__class__.init_error
        self.initialized = True

    def detect_face(self, _frame: np.ndarray) -> FaceDetectionResult:
        return FaceDetectionResult(
            status=DetectionStatus.NO_FACE_DETECTED,
            face_detected=False,
            landmarks=(),
            timestamp_ms=1,
        )

    def close(self) -> None:
        self.closed = True


class FakePhoneDetector:
    instances: list["FakePhoneDetector"] = []

    def __init__(self, **_: object) -> None:
        self.loaded = False
        self.closed = False
        self.__class__.instances.append(self)

    def load_model(self) -> None:
        self.loaded = True

    def detect_phone(self, _frame: np.ndarray) -> PhoneDetectionResult:
        return PhoneDetectionResult(
            phone_detected=False,
            detections=(),
            max_confidence=0.0,
            inference_time_ms=1.0,
            is_valid=True,
        )

    def close(self) -> None:
        self.closed = True


class MainTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeCamera.instances.clear()
        FakeFaceDetection.instances.clear()
        FakeFaceDetection.init_error = None
        FakePhoneDetector.instances.clear()

    def _run_with_key(self, key: int) -> int:
        with (
            patch.object(main, "CameraService", FakeCamera),
            patch.object(main, "FaceDetection", FakeFaceDetection),
            patch.object(main, "PhoneDetector", FakePhoneDetector),
            patch.object(main.cv2, "namedWindow"),
            patch.object(main.cv2, "imshow"),
            patch.object(main.cv2, "rectangle"),
            patch.object(main.cv2, "putText"),
            patch.object(main.cv2, "waitKey", return_value=key),
            patch.object(main.cv2, "destroyAllWindows"),
        ):
            return main.run(AppConfig())

    def test_q_and_escape_stop_camera_and_windows(self) -> None:
        for key in (ord("q"), 27):
            with self.subTest(key=key):
                FakeCamera.instances.clear()
                FakeFaceDetection.instances.clear()
                FakePhoneDetector.instances.clear()
                self.assertEqual(self._run_with_key(key), 0)
                self.assertTrue(FakeCamera.instances[-1].started)
                self.assertTrue(FakeCamera.instances[-1].stopped)
                self.assertTrue(FakeFaceDetection.instances[-1].initialized)
                self.assertTrue(FakeFaceDetection.instances[-1].closed)
                self.assertTrue(FakePhoneDetector.instances[-1].loaded)
                self.assertTrue(FakePhoneDetector.instances[-1].closed)

    def test_capture_failure_is_reported_and_camera_is_released(self) -> None:
        camera = FakeCamera()
        camera.frames.clear()
        FakeCamera.instances.append(camera)

        with (
            patch.object(main, "CameraService", return_value=camera),
            patch.object(main, "FaceDetection", FakeFaceDetection),
            patch.object(main, "PhoneDetector", FakePhoneDetector),
            patch.object(main.cv2, "namedWindow"),
            patch.object(main.cv2, "destroyAllWindows"),
            patch("builtins.print") as print_mock,
        ):
            self.assertEqual(main.run(AppConfig()), 1)

        self.assertTrue(camera.stopped)
        self.assertTrue(FakeFaceDetection.instances[-1].closed)
        self.assertTrue(FakePhoneDetector.instances[-1].closed)
        self.assertTrue(print_mock.called)

    def test_missing_model_stops_cleanly_and_releases_camera(self) -> None:
        FakeFaceDetection.init_error = FaceDetectionModelError("missing model")

        with (
            patch.object(main, "CameraService", FakeCamera),
            patch.object(main, "FaceDetection", FakeFaceDetection),
            patch.object(main, "PhoneDetector", FakePhoneDetector),
            patch.object(main.cv2, "destroyAllWindows"),
            patch("builtins.print") as print_mock,
        ):
            self.assertEqual(main.run(AppConfig()), 1)

        self.assertTrue(FakeCamera.instances[-1].stopped)
        self.assertTrue(FakeFaceDetection.instances[-1].closed)
        self.assertTrue(FakePhoneDetector.instances[-1].closed)
        self.assertTrue(print_mock.called)


if __name__ == "__main__":
    unittest.main()
