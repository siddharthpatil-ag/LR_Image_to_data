"""Turn a sideways LR photo upright before the vision model reads it.

Colab test 2026-10-27: the LR photos were taken in portrait with the form sideways, and
none of the Qwen models could read sideways handwriting (empty answers, or invented numbers).
EasyOCR (English, already used by v1) reads the photo at each angle; the angle with the most
confidently read characters is the upright one. On those photos 270 degrees scored 361 / 475
against at most 89 for the other angles. ~1 s per angle on the T4.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ..config import Settings
from ..vision.preprocess import rotate

log = logging.getLogger(__name__)


class Orienter:
    def __init__(self, settings: Settings):
        self.angles = [int(a) for a in settings.get("fields.orientation.angles", [0, 90, 270])]
        self.side = int(settings.get("fields.orientation.side_px", 960))
        self.min_conf = float(settings.get("fields.orientation.min_char_confidence", 0.3))
        self.models_dir = str(settings.path("paths.models_dir"))
        self._reader = None

    def _load(self):
        if self._reader is None:
            import easyocr
            import torch
            self._reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(),
                                          model_storage_directory=self.models_dir, verbose=False)
        return self._reader

    def scores(self, img: np.ndarray) -> dict[int, float]:
        """{angle: sum(confidence x characters)} for the photo turned by each angle."""
        import cv2

        h, w = img.shape[:2]
        if max(h, w) > self.side:
            scale = self.side / float(max(h, w))
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        reader = self._load()
        out = {}
        for angle in self.angles:
            found = reader.readtext(rotate(img, angle))
            out[angle] = round(sum(conf * len(text) for _, text, conf in found if conf >= self.min_conf), 1)
        return out

    @staticmethod
    def best(scores: dict[int, float]) -> int:
        """Highest score wins; 0 (no turn) on a tie, so an unreadable photo is left as it is."""
        if not scores:
            return 0
        top = max(scores.values())
        return 0 if scores.get(0, -1) == top else max(scores, key=scores.get)

    def close(self) -> None:
        self._reader = None
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def orientation_record(scores: dict[int, float]) -> dict[str, Any]:
    return {"rotation": Orienter.best(scores), "scores": {str(k): v for k, v in scores.items()}}
