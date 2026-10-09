"""PaddleOCR engine (PP-OCR, fast printed-text OCR; no Gujarati model).

pip install paddlepaddle paddleocr   (CPU wheel is enough for a comparison run;
paddlepaddle-gpu needs a CUDA-matched wheel)
Supports both the 3.x (`predict`) and the 2.x (`ocr`) APIs.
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

# PaddleOCR language packs: one script per model. In paddleocr 3.x the Indic
# recognisers ("hi" = Devanagari, "te", "ka", "ta") only exist in the PP-OCRv3
# generation; "en" uses the current one. There is no Gujarati pack.
_LANG_BY_STATE = {"MH": "hi", "MP": "hi", "UP": "hi", "RJ": "hi", "BR": "hi", "HR": "hi", "CG": "hi",
                  "PB": "hi", "AP": "te", "TS": "te", "KA": "ka", "TN": "ta", "GJ": "en"}
_V3_LANGS = {"hi", "te", "ka", "ta"}


class PaddleEngine(OCREngine):
    name = "paddle"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.max_side = settings.get("ocr.max_side_px", 1800)
        self.enhance = bool(settings.get("ocr.enhance_contrast", True))
        self.rotations = list(settings.get("ocr.try_rotations", [0]))
        self.rotation_min_quality = float(settings.get("ocr.rotation_min_quality", 250))
        self.min_conf = float(settings.get("ocr.paddle.min_confidence", 0.3))
        self.use_english_too = bool(settings.get("ocr.paddle.also_english", True))
        self._readers: dict[str, Any] = {}

    def _reader(self, lang: str):
        if lang not in self._readers:
            from paddleocr import PaddleOCR  # lazy, heavy

            device = "cpu"
            try:
                import paddle
                if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
                    device = "gpu:0"
            except Exception:  # noqa: BLE001
                pass
            # enable_mkldnn=False: paddlepaddle 3.x's oneDNN path crashes on the OCR graphs
            # ("ConvertPirAttribute2RuntimeAttribute not support ..."), verified 2026-10-10
            kwargs: dict[str, Any] = dict(lang=lang, device=device, enable_mkldnn=False,
                                          use_doc_orientation_classify=False, use_doc_unwarping=False,
                                          use_textline_orientation=True)
            if lang in _V3_LANGS:
                kwargs["ocr_version"] = "PP-OCRv3"
            try:        # 3.x
                self._readers[lang] = PaddleOCR(**kwargs)
            except TypeError:   # 2.x
                self._readers[lang] = PaddleOCR(lang=lang, use_angle_cls=True, show_log=False)
            log.info("paddleocr reader loaded for %s", lang)
        return self._readers[lang]

    @staticmethod
    def _read(reader, img) -> list[tuple[str, float, float, float, float, float]]:
        out = []
        if hasattr(reader, "predict"):                       # 3.x
            for res in reader.predict(img):
                d = res if isinstance(res, dict) else getattr(res, "json", {}).get("res", {}) or dict(res)
                texts, scores, polys = d.get("rec_texts", []), d.get("rec_scores", []), d.get("rec_polys", d.get("dt_polys", []))
                for t, s, poly in zip(texts, scores, polys):
                    xs = [float(p[0]) for p in poly]
                    ys = [float(p[1]) for p in poly]
                    out.append((t, float(s), min(xs), min(ys), max(xs), max(ys)))
        else:                                                # 2.x
            result = reader.ocr(img, cls=True) or []
            for page in result:
                for box, (t, s) in (page or []):
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                    out.append((t, float(s), min(xs), min(ys), max(xs), max(ys)))
        return out

    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        hints = hints or {}
        lang = _LANG_BY_STATE.get((hints.get("state") or "").upper(), "devanagari")
        langs = [lang] + (["en"] if self.use_english_too and lang != "en" else [])
        img, scale = load_image(image_path, self.max_side, self.enhance)

        best_lines: list[OCRLine] = []
        best_score, best_rot, shape = -1.0, 0, img.shape[:2]
        for i, deg in enumerate(self.rotations):
            if i > 0 and best_score >= self.rotation_min_quality:
                break
            view = rotate(img, deg)
            lines: list[OCRLine] = []
            seen: set[tuple[int, int, str]] = set()
            for lg in langs:
                for text, conf, x0, y0, x1, y1 in self._read(self._reader(lg), view):
                    key = (int(y0 // 10), int(x0 // 10), text)
                    if conf < self.min_conf or not str(text).strip() or key in seen:
                        continue
                    seen.add(key)
                    lines.append(OCRLine(text=str(text).strip(), confidence=conf, x0=x0, y0=y0, x1=x1, y1=y1))
            quality = sum(ln.confidence * len(ln.text) for ln in lines)
            if quality > best_score:
                best_score, best_lines, best_rot, shape = quality, lines, deg, view.shape[:2]

        best_lines.sort(key=lambda ln: (round(ln.y0 / 15), ln.x0))
        return Extraction(
            engine=self.name, image_path=str(image_path), lines=best_lines,
            image_w=int(shape[1]), image_h=int(shape[0]),
            meta={"languages": langs, "rotation": best_rot, "scale": float(scale), "quality": float(best_score)},
        )
