"""Real-time mobile phone detection using Ultralytics YOLO."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from config import (
    PHONE_CLASS_NAME,
    PHONE_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_PATH,
)


class PhoneDetectorError(RuntimeError):
    """Base exception for phone-detection errors."""


class PhoneDetectorModelError(PhoneDetectorError):
    """Raised when the YOLO model cannot be loaded or validated."""


@dataclass(frozen=True)
class PhoneBox:
    """Single detected mobile phone bounding box."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    class_id: int
    class_name: str


@dataclass(frozen=True)
class PhoneDetectionResult:
    """Structured per-inference output from PhoneDetector."""

    phone_detected: bool
    detections: tuple[PhoneBox, ...]
    max_confidence: float
    inference_time_ms: float | None
    is_valid: bool
    error_message: str | None = None


def _extract_class_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {}


class PhoneDetector:
    """Load a YOLO model once and detect mobile phones in BGR frames."""

    def __init__(
        self,
        model_path: str = YOLO_MODEL_PATH,
        phone_class_name: str = PHONE_CLASS_NAME,
        confidence_threshold: float = PHONE_CONFIDENCE_THRESHOLD,
        device: str | None = None,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_path.strip():
            raise ValueError("model_path must not be empty")
        if not phone_class_name.strip():
            raise ValueError("phone_class_name must not be empty")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        self.model_path = model_path
        self.phone_class_name = phone_class_name
        self.confidence_threshold = confidence_threshold
        self._requested_device = device
        self._model_loader = model_loader

        self._model: Any = None
        self._device: str = "cpu"
        self._class_names: dict[int, str] = {}
        self._target_class_ids: list[int] = []
        self._detections: tuple[PhoneBox, ...] = ()

    @property
    def device(self) -> str:
        """Execution device selected for inference ('cpu' or 'cuda')."""
        return self._device

    @property
    def target_class_ids(self) -> tuple[int, ...]:
        """Class IDs resolved from the loaded model's class mapping."""
        return tuple(self._target_class_ids)

    def load_model(self) -> None:
        """Load the YOLO model once and resolve the phone class mapping."""
        if self._model is not None:
            return

        model_file = Path(self.model_path)
        if not model_file.is_file():
            raise PhoneDetectorModelError(
                f"YOLO model file not found at '{self.model_path}'. "
                "Place the verified model weights at the configured path."
            )

        self._device = self._select_device()
        try:
            if self._model_loader is not None:
                model = self._model_loader(str(model_file))
            else:
                from ultralytics import YOLO

                model = YOLO(str(model_file))
        except Exception as exc:
            raise PhoneDetectorModelError(
                f"Unable to load YOLO model '{self.model_path}': {exc}"
            ) from exc

        class_names = _extract_class_names(getattr(model, "names", {}))
        target_name = self.phone_class_name.strip().lower()
        target_ids = [
            cid for cid, name in class_names.items()
            if name.strip().lower() == target_name
        ]
        if not target_ids:
            raise PhoneDetectorModelError(
                f"Model '{self.model_path}' does not contain class "
                f"'{self.phone_class_name}'."
            )

        self._model = model
        self._class_names = class_names
        self._target_class_ids = target_ids

    def detect_phone(self, frame: np.ndarray) -> PhoneDetectionResult:
        """Run phone detection on a BGR frame and return structured results."""
        if self._model is None:
            self._detections = ()
            return PhoneDetectionResult(
                phone_detected=False,
                detections=(),
                max_confidence=0.0,
                inference_time_ms=None,
                is_valid=False,
                error_message="PhoneDetector model is not loaded.",
            )

        if not self._is_valid_bgr_frame(frame):
            self._detections = ()
            return PhoneDetectionResult(
                phone_detected=False,
                detections=(),
                max_confidence=0.0,
                inference_time_ms=None,
                is_valid=False,
                error_message="Invalid BGR frame.",
            )

        height, width = frame.shape[:2]
        started_at = time.perf_counter()
        try:
            raw_results = self._model.predict(
                source=frame,
                conf=self.confidence_threshold,
                classes=self._target_class_ids,
                device=self._device,
                verbose=False,
            )
        except Exception as exc:
            self._detections = ()
            return PhoneDetectionResult(
                phone_detected=False,
                detections=(),
                max_confidence=0.0,
                inference_time_ms=None,
                is_valid=False,
                error_message=f"YOLO inference failed: {exc}",
            )
        inference_ms = (time.perf_counter() - started_at) * 1000.0

        detections: list[PhoneBox] = []
        target_id_set = set(self._target_class_ids)
        for result in raw_results or ():
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                parsed = self._parse_box(box, width, height, target_id_set)
                if parsed is not None:
                    detections.append(parsed)

        detections.sort(key=lambda item: item.confidence, reverse=True)
        self._detections = tuple(detections)
        max_conf = detections[0].confidence if detections else 0.0
        return PhoneDetectionResult(
            phone_detected=bool(detections),
            detections=self._detections,
            max_confidence=max_conf,
            inference_time_ms=inference_ms,
            is_valid=True,
        )

    def get_detections(self) -> tuple[PhoneBox, ...]:
        """Return detections from the most recent inference call."""
        return self._detections

    def reset(self) -> None:
        """Clear cached detections."""
        self._detections = ()

    def close(self) -> None:
        """Release model references and clear cached detections."""
        self._model = None
        self._detections = ()
        self._target_class_ids = []
        self._class_names = {}

    def _parse_box(
        self,
        box: Any,
        width: int,
        height: int,
        target_id_set: set[int],
    ) -> PhoneBox | None:
        try:
            cls_raw = box.cls
            conf_raw = box.conf
            xyxy_raw = box.xyxy
            cls_id = int(float(cls_raw[0] if hasattr(cls_raw, "__getitem__") else cls_raw))
            conf = float(conf_raw[0] if hasattr(conf_raw, "__getitem__") else conf_raw)
            coords = xyxy_raw[0] if hasattr(xyxy_raw[0], "__len__") else xyxy_raw
            x1 = max(0, min(int(round(float(coords[0]))), width - 1))
            y1 = max(0, min(int(round(float(coords[1]))), height - 1))
            x2 = max(0, min(int(round(float(coords[2]))), width - 1))
            y2 = max(0, min(int(round(float(coords[3]))), height - 1))
        except Exception:
            return None

        if cls_id not in target_id_set:
            return None
        if conf < self.confidence_threshold:
            return None
        if x2 <= x1 or y2 <= y1:
            return None

        return PhoneBox(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=conf,
            class_id=cls_id,
            class_name=self._class_names.get(cls_id, self.phone_class_name),
        )

    def _select_device(self) -> str:
        if self._requested_device is not None:
            return self._requested_device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    @staticmethod
    def _is_valid_bgr_frame(frame: object) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.ndim == 3
            and frame.shape[0] > 0
            and frame.shape[1] > 0
            and frame.shape[2] == 3
            and frame.size > 0
        )


def draw_phone_detections(
    frame: np.ndarray,
    detections: Sequence[PhoneBox],
    *,
    show_confidence: bool = True,
) -> None:
    """Draw bounding boxes and optional confidence labels for phone detections."""
    for box in detections:
        cv2.rectangle(
            frame,
            (box.x1, box.y1),
            (box.x2, box.y2),
            (114, 109, 228),
            2,
            cv2.LINE_AA,
        )
        label = (
            f"Phone {box.confidence * 100:.0f}%"
            if show_confidence
            else "Phone"
        )
        text_y = max(18, box.y1 - 8)
        cv2.putText(
            frame,
            label,
            (box.x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (114, 109, 228),
            2,
            cv2.LINE_AA,
        )
