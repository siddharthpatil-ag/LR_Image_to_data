"""Local OCR engine built on EasyOCR (CPU friendly, English + one Indic script per reader).

EasyOCR has no Gujarati model; Gujarati-only letterheads need the Claude engine.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..config import Settings
from ..schemas import Extraction, OCRLine
from .base import OCREngine
from .preprocess import load_image, rotate

log = logging.getLogger(__name__)

# languages that EasyOCR ships recognisers for (subset we care about)
_SUPPORTED = {"en", "hi", "mr", "ne", "te", "kn", "ta", "bn", "as", "ur"}
# only one non-Latin family can be combined with 'en' in a single reader
_FAMILY = {"hi": "devanagari", "mr": "devanagari", "ne": "devanagari", "te": "telugu",
           "kn": "kannada", "ta": "tamil", "bn": "bengali", "as": "bengali", "ur": "arabic"}


def _use_gpu(setting: Any) -> bool:
    """`gpu: auto` (default) uses CUDA when torch can see a GPU (Colab), else CPU."""
    if isinstance(setting, str) and setting.lower() == "auto":
        try:
            import torch
            on = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            on = False
        log.info("easyocr device: %s", "cuda" if on else "cpu")
        return on
    return bool(setting)


class EasyOCREngine(OCREngine):
    name = "easyocr"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.models_dir = settings.path("paths.models_dir")
        self.gpu = _use_gpu(settings.get("ocr.easyocr.gpu", "auto"))
        self.default_langs = list(settings.get("ocr.easyocr.default_languages", ["en", "hi"]))
        self.langs_by_state = dict(settings.get("ocr.easyocr.languages_by_state", {}))
        self.min_conf = float(settings.get("ocr.easyocr.min_confidence", 0.2))
        self.max_side = settings.get("ocr.max_side_px", 1800)
        self.enhance = bool(settings.get("ocr.enhance_contrast", True))
        self.rotations = list(settings.get("ocr.try_rotations", [0]))
        # extra rotations are only tried when the upright read looks poor
        self.rotation_min_quality = float(settings.get("ocr.rotation_min_quality", 250))
        self._readers: dict[tuple[str, ...], Any] = {}

    # ---- language selection -------------------------------------------------
    def languages_for(self, state: str | None) -> list[str]:
        langs = self.langs_by_state.get((state or "").upper(), self.default_langs)
        valid = [l for l in langs if l in _SUPPORTED]
        families = {_FAMILY[l] for l in valid if l != "en"}
        if len(families) > 1:                       # keep the first family only
            keep = _FAMILY[[l for l in valid if l != "en"][0]]
            valid = [l for l in valid if l == "en" or _FAMILY[l] == keep]
        if not valid:
            valid = ["en"]
        if valid != langs:
            log.debug("state %s: languages %s -> %s (EasyOCR constraints)", state, langs, valid)
        return valid

    def _reader(self, langs: list[str]):
        key = tuple(langs)
        if key not in self._readers:
            import easyocr  # lazy: heavy import

            log.info("loading EasyOCR reader for %s (first call downloads weights)", langs)
            self._readers[key] = easyocr.Reader(
                langs, gpu=self.gpu, model_storage_directory=str(self.models_dir),
                download_enabled=True, verbose=False,
            )
        return self._readers[key]

    # ---- extraction -----------------------------------------------------------
    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        hints = hints or {}
        langs = self.languages_for(hints.get("state"))
        reader = self._reader(langs)
        img, scale = load_image(image_path, self.max_side, self.enhance)

        best_lines: list[OCRLine] = []
        best_score, best_rot, shape = -1.0, 0, img.shape[:2]
        for i, deg in enumerate(self.rotations):
            if i > 0 and best_score >= self.rotation_min_quality:
                break                                   # upright read is good enough
            view = rotate(img, deg)
            raw = reader.readtext(view, detail=1, paragraph=False)
            lines = []
            for box, text, conf in raw:
                if conf < self.min_conf or not str(text).strip():
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                lines.append(OCRLine(text=str(text).strip(), confidence=float(conf),
                                     x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys)))
            # quality proxy: confident characters read
            quality = sum(ln.confidence * len(ln.text) for ln in lines)
            if quality > best_score:
                best_score, best_lines, best_rot, shape = quality, lines, deg, view.shape[:2]

        best_lines.sort(key=lambda ln: (round(ln.y0 / 15), ln.x0))     # reading order
        return Extraction(
            engine=self.name, image_path=str(image_path), lines=best_lines,
            image_w=int(shape[1]), image_h=int(shape[0]),
            meta={"languages": langs, "rotation": best_rot, "scale": float(scale), "quality": float(best_score)},
        )
