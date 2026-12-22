import unittest
from unittest.mock import patch

import numpy as np

from services.frame_processor import FrameProcessor, InvalidFrameError


class FrameProcessorTests(unittest.TestCase):
    def test_horizontal_flip_and_resize(self) -> None:
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        frame[:, 0] = 10
        frame[:, 2] = 200
        processor = FrameProcessor(horizontal_flip=True, resize_to=(6, 4))

        result = processor.process(frame)

        self.assertEqual(result.shape, (4, 6, 3))
        self.assertTrue(np.all(result[:, 0] == 200))
        self.assertTrue(np.all(result[:, -1] == 10))

    def test_invalid_frame_is_rejected(self) -> None:
        processor = FrameProcessor()

        with self.assertRaises(InvalidFrameError):
            processor.process(np.array([]))

    def test_fps_uses_elapsed_time(self) -> None:
        processor = FrameProcessor()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)

        with patch(
            "services.frame_processor.time.perf_counter", side_effect=(10.0, 12.0)
        ):
            processor.process(frame)
            processor.process(frame)

        self.assertEqual(processor.fps, 1.0)


if __name__ == "__main__":
    unittest.main()
