"""Surya OCR engine (GPU document OCR, 90+ languages incl. Gujarati).

https://github.com/VikParuchuri/surya  - pip install "surya-ocr==0.14.*"
Detection + recognition with line boxes, so the same letterhead heuristics as the
EasyOCR engine apply on top. Needs a GPU to be practical (T4: ~1-3 s per image).

Version note (2026-10-10): surya 0.15+ replaced the detector/recogniser pair with a
vision-language model served through a llama.cpp binary; its `RecognitionPredictor`
returns layout blocks as HTML and has no `det_predictor`. This engine targets the
0.9 - 0.14 API (last classic release 0.14.7) and fails with a clear message otherwise.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..schemas import Extraction, OCRLine
from .base import OCREngine
from .preprocess import load_image, rotate

log = logging.getLogger(__name__)


class SuryaEngine(OCREngine):
    name = "surya"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.max_side = settings.get("ocr.max_side_px", 1800)
        self.enhance = bool(settings.get("ocr.enhance_contrast", True))
        self.rotations = list(settings.get("ocr.try_rotations", [0]))
        self.rotation_min_quality = float(settings.get("ocr.rotation_min_quality", 250))
        self.min_conf = float(settings.get("ocr.surya.min_confidence", 0.3))
        self._run = None            # callable(pil_image, langs) -> list[(text, conf, x0, y0, x1, y1)]

    # ---- model loading (three generations of the surya API) --------------------
    def _load(self):
        if self._run is not None:
            return self._run
        import inspect

        import re
        tag = re.compile(r"<[^>]+>")                      # surya marks bold/italic/math with HTML tags

        def lines_of(pred):
            return [(tag.sub("", ln.text), float(ln.confidence or 0), *ln.bbox) for ln in pred.text_lines]

        device, dtype = "cpu", None
        try:
            import torch
            if torch.cuda.is_available():
                device, dtype = "cuda", torch.float16
        except Exception:  # noqa: BLE001
            pass

        def with_device(cls):
            """Predictor constructors grew device/dtype arguments over time."""
            params = inspect.signature(cls.__init__).parameters
            kw = {}
            if "device" in params:
                kw["device"] = device
            if "dtype" in params and dtype is not None:
                kw["dtype"] = dtype
            return cls(**kw)

        errors = []
        try:                                       # surya 0.9 - 0.14 (pinned on Colab): det + rec predictors
            from surya.detection import DetectionPredictor
            from surya.recognition import RecognitionPredictor

            det = with_device(DetectionPredictor)
            rec = with_device(RecognitionPredictor)
            call_params = inspect.signature(rec.__call__).parameters
            if "det_predictor" not in call_params:
                raise TypeError("RecognitionPredictor without det_predictor (surya >= 0.15 serves a "
                                "VLM through llama.cpp; pin surya-ocr==0.14.*)")
            extra = {"sort_lines": True} if "sort_lines" in call_params else {}
            takes_langs = "langs" in call_params

            def run(img, langs):
                if takes_langs:
                    return lines_of(rec([img], langs=[langs], det_predictor=det, **extra)[0])
                return lines_of(rec([img], det_predictor=det, **extra)[0])
            self._run, api = run, "predictor"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"predictor: {type(exc).__name__}: {exc}")
            try:                                   # surya 0.14.x alt layout: foundation model + predictors
                from surya.detection import DetectionPredictor
                from surya.foundation import FoundationPredictor
                from surya.recognition import RecognitionPredictor

                det = with_device(DetectionPredictor)
                rec = RecognitionPredictor(with_device(FoundationPredictor))

                def run(img, langs):
                    return lines_of(rec([img], det_predictor=det)[0])
                self._run, api = run, "foundation"
            except Exception as exc2:  # noqa: BLE001
                errors.append(f"foundation: {type(exc2).__name__}: {exc2}")
                try:                               # surya <= 0.8: run_ocr with explicit models
                    from surya.model.detection.model import load_model as load_det, load_processor as load_det_proc
                    from surya.model.recognition.model import load_model as load_rec
                    from surya.model.recognition.processor import load_processor as load_rec_proc
                    from surya.ocr import run_ocr

                    det_m, det_p, rec_m, rec_p = load_det(), load_det_proc(), load_rec(), load_rec_proc()

                    def run(img, langs):
                        return lines_of(run_ocr([img], [langs], det_m, det_p, rec_m, rec_p)[0])
                    self._run, api = run, "run_ocr"
                except Exception as exc3:  # noqa: BLE001
                    errors.append(f"run_ocr: {type(exc3).__name__}: {exc3}")
                    raise RuntimeError("surya: no usable API; " + " | ".join(errors)) from exc3
        if errors:
            log.warning("surya: fell back to the %s API (%s)", api, " | ".join(errors))
        log.info("surya loaded (%s API, device=%s)", api, device)
        return self._run

    @staticmethod
    def _langs(state: str | None) -> list[str]:
        by_state = {"GJ": ["en", "gu"], "AP": ["en", "te"], "TS": ["en", "te"], "KA": ["en", "kn"],
                    "TN": ["en", "ta"], "MH": ["en", "mr", "hi"]}
        return by_state.get((state or "").upper(), ["en", "hi"])

    # ---- extraction ----------------------------------------------------------------
    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        from PIL import Image

        hints = hints or {}
        run = self._load()
        langs = self._langs(hints.get("state"))
        img, scale = load_image(image_path, self.max_side, self.enhance)

        best_lines: list[OCRLine] = []
        best_score, best_rot, shape = -1.0, 0, img.shape[:2]
        for i, deg in enumerate(self.rotations):
            if i > 0 and best_score >= self.rotation_min_quality:
                break
            view = rotate(img, deg)
            pil = Image.fromarray(view[:, :, ::-1])           # BGR -> RGB
            lines = []
            for text, conf, x0, y0, x1, y1 in run(pil, langs):
                if conf < self.min_conf or not str(text).strip():
                    continue
                lines.append(OCRLine(text=str(text).strip(), confidence=conf,
                                     x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1)))
            quality = sum(ln.confidence * len(ln.text) for ln in lines)
            if quality > best_score:
                best_score, best_lines, best_rot, shape = quality, lines, deg, view.shape[:2]

        best_lines.sort(key=lambda ln: (round(ln.y0 / 15), ln.x0))
        return Extraction(
            engine=self.name, image_path=str(image_path), lines=best_lines,
            image_w=int(shape[1]), image_h=int(shape[0]),
            meta={"languages": langs, "rotation": best_rot, "scale": float(scale), "quality": float(best_score)},
        )
