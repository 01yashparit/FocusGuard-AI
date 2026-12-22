from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from detection.phone_detection import (
    PhoneDetector,
    PhoneDetectorModelError,
)


class _FakeBox:
    def __init__(self, cls_id: int, conf: float, xyxy: tuple[float, float, float, float]) -> None:
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [xyxy]


class _FakeModel:
    def __init__(self, names: dict[int, str], boxes: list[_FakeBox] | Exception) -> None:
        self.names = names
        self._boxes = boxes

    def predict(self, **_: object) -> list[object]:
        if isinstance(self._boxes, Exception):
            raise self._boxes
        return [SimpleNamespace(boxes=self._boxes)]


class PhoneDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model_path = str(Path(__file__).resolve().parents[1] / "config.py")

    def test_phone_detected_and_filters_class_and_confidence(self) -> None:
        boxes = [
            _FakeBox(67, 0.85, (10, 20, 120, 200)),  # valid phone
            _FakeBox(67, 0.30, (5, 5, 50, 50)),      # low confidence
            _FakeBox(0, 0.95, (0, 0, 200, 200)),     # person (wrong class)
        ]
        detector = PhoneDetector(
            model_path=self.model_path,
            phone_class_name="cell phone",
            confidence_threshold=0.55,
            device="cpu",
            model_loader=lambda _path: _FakeModel({0: "person", 67: "cell phone"}, boxes),
        )
        detector.load_model()
        self.assertEqual(detector.target_class_ids, (67,))

        result = detector.detect_phone(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertTrue(result.is_valid)
        self.assertTrue(result.phone_detected)
        self.assertEqual(len(result.detections), 1)
        self.assertAlmostEqual(result.max_confidence, 0.85, places=6)
        self.assertEqual(result.detections[0].class_id, 67)

    def test_no_phone_multiple_objects_and_inference_error(self) -> None:
        detector = PhoneDetector(
            model_path=self.model_path,
            device="cpu",
            model_loader=lambda _path: _FakeModel(
                {0: "person", 67: "cell phone"},
                [_FakeBox(0, 0.99, (0, 0, 100, 100))],
            ),
        )
        detector.load_model()
        result = detector.detect_phone(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertTrue(result.is_valid)
        self.assertFalse(result.phone_detected)
        self.assertEqual(result.detections, ())

        # Inference error handled safely without crashing.
        err_detector = PhoneDetector(
            model_path=self.model_path,
            device="cpu",
            model_loader=lambda _path: _FakeModel(
                {67: "cell phone"}, RuntimeError("mock inference failure")
            ),
        )
        err_detector.load_model()
        err_result = err_detector.detect_phone(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertFalse(err_result.is_valid)
        self.assertFalse(err_result.phone_detected)
        self.assertEqual(err_detector.get_detections(), ())

    def test_missing_model_and_invalid_frame(self) -> None:
        missing = PhoneDetector(model_path="models/nonexistent_phone.pt", device="cpu")
        with self.assertRaises(PhoneDetectorModelError):
            missing.load_model()

        detector = PhoneDetector(
            model_path=self.model_path,
            device="cpu",
            model_loader=lambda _path: _FakeModel({67: "cell phone"}, []),
        )
        detector.load_model()
        invalid = detector.detect_phone(np.zeros((0, 0, 3), dtype=np.uint8))
        self.assertFalse(invalid.is_valid)
        self.assertFalse(invalid.phone_detected)

        detector.close()
        self.assertEqual(detector.get_detections(), ())


if __name__ == "__main__":
    unittest.main()
