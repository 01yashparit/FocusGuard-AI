import math
import unittest

import numpy as np

from detection.face_detection import (
    FACIAL_REGION_INDICES,
    LEFT_EYE_EAR_INDICES,
    LandmarkPoint,
    RIGHT_EYE_EAR_INDICES,
    draw_face_landmarks,
    get_region_landmarks,
    normalized_to_pixel,
)


class LandmarkUtilsTests(unittest.TestCase):
    def test_normalized_to_pixel_valid_coordinates(self) -> None:
        self.assertEqual(normalized_to_pixel(0.0, 0.0, 640, 480), (0, 0))
        self.assertEqual(normalized_to_pixel(1.0, 1.0, 640, 480), (639, 479))
        self.assertEqual(normalized_to_pixel(0.5, 0.5, 101, 201), (50, 100))

    def test_normalized_to_pixel_rejects_invalid_inputs(self) -> None:
        self.assertIsNone(normalized_to_pixel(-0.01, 0.5, 640, 480))
        self.assertIsNone(normalized_to_pixel(0.5, 1.01, 640, 480))
        self.assertIsNone(normalized_to_pixel(math.nan, 0.5, 640, 480))
        self.assertIsNone(normalized_to_pixel(0.5, math.inf, 640, 480))
        self.assertIsNone(normalized_to_pixel(0.5, 0.5, 0, 480))
        self.assertIsNone(normalized_to_pixel(0.5, 0.5, 640, 0))

    def test_facial_region_indices_and_ear_subsets(self) -> None:
        expected_regions = {
            "left_eye",
            "right_eye",
            "left_eyebrow",
            "right_eyebrow",
            "nose",
            "mouth",
            "face_outline",
        }
        self.assertEqual(set(FACIAL_REGION_INDICES.keys()), expected_regions)
        for region, indices in FACIAL_REGION_INDICES.items():
            self.assertGreater(len(indices), 0, msg=region)
            self.assertTrue(all(0 <= idx < 478 for idx in indices), msg=region)

        self.assertTrue(
            set(LEFT_EYE_EAR_INDICES).issubset(FACIAL_REGION_INDICES["left_eye"])
        )
        self.assertTrue(
            set(RIGHT_EYE_EAR_INDICES).issubset(FACIAL_REGION_INDICES["right_eye"])
        )

    def test_get_region_landmarks(self) -> None:
        landmarks = [
            LandmarkPoint(i / 500.0, i / 500.0, 0.0) for i in range(478)
        ]
        left_eye = get_region_landmarks(landmarks, "left_eye")
        self.assertEqual(len(left_eye), len(FACIAL_REGION_INDICES["left_eye"]))
        self.assertEqual(get_region_landmarks([], "left_eye"), ())
        with self.assertRaises(KeyError):
            get_region_landmarks(landmarks, "unknown_region")

    def test_draw_face_landmarks_skips_out_of_bounds_points(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        landmarks = [LandmarkPoint(0.5, 0.5, 0.0) for _ in range(478)]
        landmarks[362] = LandmarkPoint(1.5, -0.2, 0.0)

        draw_face_landmarks(
            frame,
            landmarks,
            show_face_landmarks=True,
            show_eye_landmarks=True,
            show_face_outline=True,
        )
        self.assertGreater(int(frame.sum()), 0)

        blank_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        draw_face_landmarks(
            blank_frame,
            landmarks,
            show_face_landmarks=False,
            show_eye_landmarks=False,
            show_face_outline=False,
        )
        self.assertEqual(int(blank_frame.sum()), 0)


if __name__ == "__main__":
    unittest.main()
