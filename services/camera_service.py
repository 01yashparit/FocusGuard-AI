"""Webcam lifecycle and frame capture."""

from collections.abc import Callable
from typing import Protocol, TypeGuard

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Base exception for webcam errors."""


class CameraInitializationError(CameraError):
    """Raised when the requested camera cannot be opened."""


class FrameCaptureError(CameraError):
    """Raised when the camera does not provide a valid frame."""


class CameraReleaseError(CameraError):
    """Raised when the camera cannot be released cleanly."""


class CaptureDevice(Protocol):
    def isOpened(self) -> bool: ...

    def set(self, propId: int, value: float) -> bool: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...


class CameraService:
    """Open, read from, and release a single OpenCV camera."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int | None = None,
        height: int | None = None,
        capture_factory: Callable[[int], CaptureDevice] | None = None,
    ) -> None:
        if camera_index < 0:
            raise ValueError("camera_index must be zero or greater")
        if width is not None and width <= 0:
            raise ValueError("width must be greater than zero")
        if height is not None and height <= 0:
            raise ValueError("height must be greater than zero")

        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._capture: CaptureDevice | None = None

    def start(self) -> None:
        """Open the configured camera once and request its resolution."""
        if self.is_running():
            return
        if self._capture is not None:
            self.stop()

        try:
            capture = self._capture_factory(self.camera_index)
            if not capture.isOpened():
                capture.release()
                raise CameraInitializationError(self._initialization_message())

            self._capture = capture
            if self.width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
            if self.height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        except CameraInitializationError:
            raise
        except (cv2.error, OSError) as exc:
            raise CameraInitializationError(
                f"{self._initialization_message()} Details: {exc}"
            ) from exc


    def read_frame(self) -> np.ndarray:
        """Return the next valid BGR frame or raise a capture error."""
        if not self.is_running():
            raise FrameCaptureError("Camera is not running; call start() first.")

        assert self._capture is not None
        try:
            success, frame = self._capture.read()
        except (cv2.error, OSError) as exc:
            raise FrameCaptureError(f"Unable to read from the camera: {exc}") from exc

        if not success or not self._is_valid_frame(frame):
            raise FrameCaptureError(
                "The camera did not return a valid frame. Check the connection "
                "and try restarting the camera."
            )
        return frame

    def stop(self) -> None:
        """Release the active camera; safe to call more than once."""
        capture, self._capture = self._capture, None
        if capture is None:
            return
        try:
            capture.release()
        except (cv2.error, OSError) as exc:
            raise CameraReleaseError(f"Unable to release the camera: {exc}") from exc

    def is_running(self) -> bool:
        """Return whether the camera handle is currently open."""
        return self._capture is not None and self._capture.isOpened()

    @staticmethod
    def _is_valid_frame(frame: object) -> TypeGuard[np.ndarray]:
        return (
            isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[0] > 0
            and frame.shape[1] > 0
            and frame.shape[2] == 3
            and frame.size > 0
        )

    def _initialization_message(self) -> str:
        return (
            f"Unable to initialize camera {self.camera_index}. Confirm that the "
            "webcam is connected, camera permission is granted, and no other "
            "application is using it."
        )
