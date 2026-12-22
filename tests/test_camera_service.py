import unittest

import cv2
import numpy as np

from services.camera_service import (
    CameraInitializationError,
    CameraService,
    FrameCaptureError,
)


class FakeCapture:
    def __init__(self, opened: bool = True, reads: list[tuple[bool, object]] | None = None):
        self.opened = opened
        self.reads = list(reads or [(True, np.zeros((4, 6, 3), dtype=np.uint8))])
        self.properties: dict[int, float] = {}
        self.release_count = 0

    def isOpened(self) -> bool:
        return self.opened

    def set(self, property_id: int, value: float) -> bool:
        self.properties[property_id] = value
        return True

    def read(self) -> tuple[bool, object]:
        return self.reads.pop(0)

    def release(self) -> None:
        self.release_count += 1
        self.opened = False


class CameraServiceTests(unittest.TestCase):
    def test_start_configures_camera_and_stop_releases_it(self) -> None:
        frame = np.zeros((4, 6, 3), dtype=np.uint8)
        capture = FakeCapture(reads=[(True, frame)])
        factory_calls: list[int] = []

        def capture_factory(index: int) -> FakeCapture:
            factory_calls.append(index)
            return capture

        service = CameraService(0, 640, 480, capture_factory)

        service.start()
        service.start()
        self.assertTrue(service.is_running())
        self.assertEqual(factory_calls, [0])
        self.assertEqual(capture.properties[cv2.CAP_PROP_FRAME_WIDTH], 640.0)
        self.assertEqual(capture.properties[cv2.CAP_PROP_FRAME_HEIGHT], 480.0)
        self.assertIs(service.read_frame(), frame)
        service.stop()

        self.assertEqual(capture.release_count, 1)
        self.assertFalse(service.is_running())

    def test_start_reports_camera_initialization_failure(self) -> None:
        capture = FakeCapture(opened=False)
        service = CameraService(capture_factory=lambda _: capture)

        with self.assertRaisesRegex(CameraInitializationError, "permission"):
            service.start()

        self.assertEqual(capture.release_count, 1)

    def test_read_failure_and_invalid_frame_are_reported(self) -> None:
        capture = FakeCapture(reads=[(False, None)])
        service = CameraService(capture_factory=lambda _: capture)
        service.start()

        with self.assertRaises(FrameCaptureError):
            service.read_frame()

        invalid_capture = FakeCapture(reads=[(True, np.array([]))])
        invalid_service = CameraService(capture_factory=lambda _: invalid_capture)
        invalid_service.start()
        with self.assertRaises(FrameCaptureError):
            invalid_service.read_frame()


if __name__ == "__main__":
    unittest.main()
