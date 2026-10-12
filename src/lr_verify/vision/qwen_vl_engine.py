"""Local vision-language model engine: Qwen2.5-VL reads the LR and answers in JSON.

Open weights, runs on the user's own Colab GPU, so no data leaves the Google account.
Used as the SECOND reader (ocr.second_pass in settings.yaml): EasyOCR reads every photo,
Qwen re-reads only the photos EasyOCR could not settle (REVIEW / MISMATCH / NO_TEXT).

The model is NOT told which transporter the system expects: it must report what is
printed, otherwise it would happily "find" the expected name and create false matches.

Weights (~7.5 GB for the 3B model) download once: the Colab notebook puts them in
MyDrive/LR_verify/models/<model> and passes that folder in LR_QWEN_MODEL, so later sessions
load them from Drive instead of downloading again.

pip install transformers accelerate bitsandbytes qwen-vl-utils
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from ..config import Settings
from ..schemas import Extraction, OCRLine
from .base import OCREngine
from .claude_engine import _SYSTEM_PROMPT
from .preprocess import load_image

log = logging.getLogger(__name__)

# a short line list keeps generation time down (~15-25 tokens/s on a T4)
_USER_PROMPT = """Read this Lorry Receipt photo and return a JSON object with exactly these keys:
{
  "transporter_name_as_printed": string|null,   // the transport company name exactly as printed, in its original script
  "transporter_name_latin": string|null,        // the same name in English letters (transliterate if needed)
  "script": "latin"|"devanagari"|"gujarati"|"telugu"|"kannada"|"tamil"|"other"|null,
  "is_handwritten": boolean,                    // true if the transporter name itself is handwritten
  "is_lorry_receipt": boolean,                  // false if the photo is a tax invoice or another document
  "lr_number": string|null,                     // LR / bilty / GC / waybill number if visible
  "gstin": string|null,                         // the TRANSPORTER's GST number if printed on its letterhead
  "phone": string|null,                         // one phone number printed on the transporter letterhead
  "consignor": string|null,
  "consignee": string|null,
  "other_company_names": [string],              // other business names visible (max 3)
  "text_lines": [string],                       // the letterhead lines only, top to bottom (max 5)
  "confidence": number,                         // 0..1 that transporter_name_as_printed is the issuing transporter
  "evidence": string                            // max 12 words: why you chose it
}
Keep every string short. No markdown, JSON only."""

_FIELD = {k: re.compile(r'"%s"\s*:\s*(null|"((?:[^"\\]|\\.)*)")' % k) for k in
          ("transporter_name_as_printed", "transporter_name_latin", "script", "lr_number", "gstin", "phone",
           "consignor", "consignee", "evidence")}


def _salvage(text: str) -> dict[str, Any] | None:
    """Pull the scalar fields out of a truncated / malformed JSON answer."""
    data: dict[str, Any] = {}
    for key, rx in _FIELD.items():
        m = rx.search(text)
        if m:
            data[key] = None if m.group(1) == "null" else bytes(m.group(2), "utf-8").decode("unicode_escape", "ignore")
    if not data.get("transporter_name_as_printed") and not data.get("transporter_name_latin"):
        return None
    data["confidence"] = 0.6
    data["truncated"] = True
    return data


class QwenVLEngine(OCREngine):
    name = "qwen_vl"

    def __init__(self, settings: Settings):
        import os
        # LR_QWEN_MODEL = a local folder with the weights (the Colab notebook keeps them in Drive)
        self.model_name = os.getenv("LR_QWEN_MODEL") or settings.get("ocr.qwen_vl.model",
                                                                      "Qwen/Qwen2.5-VL-3B-Instruct")
        self.load_in_4bit = bool(settings.get("ocr.qwen_vl.load_in_4bit", False))
        self.max_new_tokens = int(settings.get("ocr.qwen_vl.max_new_tokens", 400))
        self.max_side = int(settings.get("ocr.qwen_vl.max_image_side_px", 1280))
        self.max_pixels = int(settings.get("ocr.qwen_vl.max_pixels", 1280 * 28 * 28))
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        except ImportError:  # pragma: no cover  (newer transformers)
            from transformers import AutoModelForImageTextToText as ModelCls
        from transformers import AutoProcessor

        kwargs: dict[str, Any] = {"device_map": "auto"}
        if torch.cuda.is_available():
            # T4 has no bfloat16; fp16 is fast and fits the 3B model (~7.5 GB) easily
            kwargs["dtype"] = torch.float16
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            log.warning("qwen_vl: no CUDA device - expect minutes per image")
        t0 = time.time()
        log.info("loading %s (4bit=%s)", self.model_name, self.load_in_4bit)
        try:
            self._model = ModelCls.from_pretrained(self.model_name, **kwargs).eval()
        except TypeError:  # older transformers: 'torch_dtype' instead of 'dtype'
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            self._model = ModelCls.from_pretrained(self.model_name, **kwargs).eval()
        self._processor = AutoProcessor.from_pretrained(self.model_name, max_pixels=self.max_pixels)
        log.info("qwen_vl ready in %.0f s", time.time() - t0)

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, flags=re.S)
            if not m:
                raise
            return json.loads(m.group(0))

    def _ask(self, pil_image, prompt: str) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image", "image": pil_image},
                                                 {"type": "text", "text": prompt}]}]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(text=[text], images=image_inputs, videos=video_inputs,
                                 padding=True, return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        from PIL import Image

        self._load()
        t0 = time.time()
        img, _ = load_image(image_path, self.max_side, enhance=False)
        pil = Image.fromarray(img[:, :, ::-1])
        raw = self._ask(pil, _USER_PROMPT)
        try:
            data = self._parse_json(raw)
        except Exception:  # noqa: BLE001
            data = _salvage(raw)
            if data is None:
                return Extraction(engine=self.name, image_path=str(image_path),
                                  error=f"model did not return JSON: {raw[:200]!r}")
            log.warning("qwen_vl: answer truncated, salvaged name %r", data.get("transporter_name_as_printed"))

        lines = [OCRLine(text=str(t), confidence=0.9) for t in (data.get("text_lines") or []) if t]
        for extra in (data.get("other_company_names") or []):
            if extra:
                lines.append(OCRLine(text=str(extra), confidence=0.5))
        # the transporter's own GST / phone go in as lines so the learning loop can
        # fingerprint them exactly like it does for OCR engines
        for key, label in (("gstin", "GSTIN"), ("phone", "Mob")):
            if data.get(key):
                lines.append(OCRLine(text=f"{label} {data[key]}", confidence=0.8))
        name = data.get("transporter_name_as_printed") or None
        candidates = []
        if name:
            candidates.append({"text": name, "score": round(100 * float(data.get("confidence") or 0), 1),
                               "reasons": [data.get("evidence") or "qwen_vl"]})
        try:
            confidence = float(data.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        return Extraction(
            engine=self.name, image_path=str(image_path), lines=lines,
            transporter_name=name,
            transporter_name_latin=data.get("transporter_name_latin") or None,
            candidates=candidates,
            lr_number=data.get("lr_number") or None,
            script=data.get("script"),
            confidence=confidence,
            image_w=int(pil.width), image_h=int(pil.height),
            meta={"model": self.model_name, "is_handwritten": bool(data.get("is_handwritten", False)),
                  "is_lorry_receipt": data.get("is_lorry_receipt"),
                  "consignor": data.get("consignor"), "consignee": data.get("consignee"),
                  "evidence": data.get("evidence"), "truncated": bool(data.get("truncated", False)),
                  "seconds": round(time.time() - t0, 1)},
        )
