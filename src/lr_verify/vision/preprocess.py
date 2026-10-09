"""Image loading and light enhancement shared by the engines."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: Path, max_side: int | None = 1800, enhance: bool = True) -> tuple[np.ndarray, float]:
    """Returns (BGR image, scale) where scale = new/old size."""
    data = np.fromfile(str(path), dtype=np.uint8)          # handles non-ascii paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    scale = 1.0
    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if enhance:
        img = enhance_contrast(img)
    return img, scale


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    """CLAHE on the luminance channel: helps faded / unevenly lit phone photos."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_ch = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def rotate(img: np.ndarray, degrees: int) -> np.ndarray:
    if degrees % 360 == 0:
        return img
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[degrees % 360]
    return cv2.rotate(img, code)


def encode_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf.tobytes()
