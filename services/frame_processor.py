"""Lightweight validation and processing for captured video frames."""

import time

import cv2
import numpy as np


class InvalidFrameError(ValueError):
    """Raised when a frame is not a non-empty three-channel image."""


class FrameProcessor:
    """Validate, optionally flip/resize, and measure processed-frame FPS."""

    def __init__(
        self,
        horizontal_flip: bool = False,
        resize_to: tuple[int, int] | None = None,
    ) -> None:
        if resize_to is not None and (resize_to[0] <= 0 or resize_to[1] <= 0):
            raise ValueError("resize_to dimensions must be greater than zero")

        self.horizontal_flip = horizontal_flip
        self.resize_to = resize_to
        self._fps = 0.0
        self._fps_window_start: float | None = None
        self._frames_in_window = 0

    @property
    def fps(self) -> float:
        """Measured processing throughput for the most recent FPS window."""
        return self._fps

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Validate and preprocess a BGR frame without needless copies."""
        self.validate_frame(frame)
        processed = cv2.flip(frame, 1) if self.horizontal_flip else frame
        if self.resize_to is not None:
            processed = cv2.resize(
                processed, self.resize_to, interpolation=cv2.INTER_AREA
            )
        processed = np.ascontiguousarray(processed)
        self._update_fps(time.perf_counter())
        return processed

    @staticmethod
    def validate_frame(frame: np.ndarray) -> None:
        """Reject missing, empty, or malformed camera frames."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[0] <= 0
            or frame.shape[1] <= 0
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise InvalidFrameError(
                "Received an invalid frame; expected a non-empty BGR image."
            )

    def _update_fps(self, now: float) -> None:
        if self._fps_window_start is None:
            self._fps_window_start = now

        self._frames_in_window += 1
        elapsed = now - self._fps_window_start
        if elapsed >= 1.0:
            self._fps = self._frames_in_window / elapsed
            self._frames_in_window = 0
            self._fps_window_start = now
