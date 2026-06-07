from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

# MediaPipe Face Mesh landmark indices around the eyelids.
LEFT_EYE_INDICES = (
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
)
RIGHT_EYE_INDICES = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)


@dataclass(frozen=True)
class EyeCrop:
    image: np.ndarray
    box: tuple[int, int, int, int]


def _landmark_to_pixel(landmark, width: int, height: int) -> tuple[int, int]:
    x = int(np.clip(landmark.x, 0.0, 1.0) * (width - 1))
    y = int(np.clip(landmark.y, 0.0, 1.0) * (height - 1))
    return x, y


def crop_eye(
    frame_bgr: np.ndarray,
    landmarks: Sequence,
    indices: Iterable[int],
    padding_ratio: float = 0.55,
    min_size: int = 8,
) -> EyeCrop | None:
    """Crop an eye region using normalized MediaPipe landmarks."""
    height, width = frame_bgr.shape[:2]
    points = [_landmark_to_pixel(landmarks[index], width, height) for index in indices]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]

    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    eye_w = max(x2 - x1, 1)
    eye_h = max(y2 - y1, 1)

    pad_x = int(eye_w * padding_ratio)
    pad_y = int(max(eye_h * padding_ratio, eye_w * 0.22))

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    return EyeCrop(image=crop, box=(x1, y1, x2, y2))


def face_box(landmarks: Sequence, frame_shape) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    points = [_landmark_to_pixel(landmark, width, height) for landmark in landmarks]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return max(0, min(xs)), max(0, min(ys)), min(width, max(xs)), min(height, max(ys))


def draw_box(frame_bgr: np.ndarray, box: tuple[int, int, int, int], color, thickness: int = 2) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, thickness)
