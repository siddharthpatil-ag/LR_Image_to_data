"""Vision-LLM engine: Claude reads the LR and returns structured JSON.

Best accuracy on handwritten / skewed / Gujarati-Kannada letterheads, at an API
cost per image. Requires ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from ..config import Settings
from ..schemas import Extraction, OCRLine
from .base import OCREngine
from .preprocess import encode_jpeg, load_image

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an expert at reading Indian logistics documents (Lorry Receipts / bilty / waybills / GC notes).
A Lorry Receipt is issued BY a transport company. Its name is printed in the letterhead (usually the largest text near the top, often with a logo, phone numbers, GST number, branch list) and is sometimes repeated at the bottom as "For <COMPANY NAME>".
The letterhead may be in English, Hindi, Marathi, Gujarati, Telugu, Kannada or Tamil.
Do NOT confuse the transporter with the consignor/sender (typically ULink Agritech / AgroStar), the consignee/receiver (a retail store), or company names printed on other papers visible in the photo.
Reply with JSON only."""

_USER_PROMPT = """Read this Lorry Receipt photo and return a JSON object with exactly these keys:
{
  "transporter_name_as_printed": string|null,   // the transport company name exactly as printed, in its original script
  "transporter_name_latin": string|null,        // the same name in English letters (transliterate if needed)
  "script": "latin"|"devanagari"|"gujarati"|"telugu"|"kannada"|"tamil"|"other"|null,
  "is_handwritten": boolean,                    // true if the transporter name itself is handwritten
  "lr_number": string|null,                     // LR / bilty / GC / waybill number if visible
  "consignor": string|null,
  "consignee": string|null,
  "other_company_names": [string],              // any other business names visible (branches, other papers)
  "text_lines": [string],                       // the main printed text lines of the letterhead area, top to bottom (max 15)
  "confidence": number,                         // 0..1 that transporter_name_as_printed is the issuing transporter
  "evidence": string                            // one sentence: why you chose it
}
%s"""


class ClaudeVisionEngine(OCREngine):
    name = "claude"

    def __init__(self, settings: Settings):
        api_key = settings.anthropic_api_key
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (see .env.example)")
        from anthropic import Anthropic  # lazy

        self.client = Anthropic(api_key=api_key)
        self.model = settings.get("ocr.claude.model", "claude-sonnet-5")
        self.max_tokens = int(settings.get("ocr.claude.max_tokens", 1024))
        self.temperature = float(settings.get("ocr.claude.temperature", 0))
        self.max_side = int(settings.get("ocr.claude.max_image_side_px", 1600))

    def _image_block(self, image_path: Path) -> dict[str, Any]:
        img, _ = load_image(image_path, self.max_side, enhance=False)
        data = base64.standard_b64encode(encode_jpeg(img, 88)).decode()
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", text, flags=re.S)
            if not m:
                raise
            return json.loads(m.group(0))

    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        hints = hints or {}
        hint_txt = ""
        if hints.get("system_name"):
            hint_txt = (f"\nContext (do not let it bias your reading; report what is printed): "
                        f"the system expects transporter '{hints['system_name']}'.")
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": [
                self._image_block(image_path),
                {"type": "text", "text": _USER_PROMPT % hint_txt},
            ]}],
        )
        text = "".join(getattr(b, "text", "") for b in resp.content)
        data = self._parse_json(text)

        lines = [OCRLine(text=str(t), confidence=0.9) for t in (data.get("text_lines") or []) if t]
        for extra in (data.get("other_company_names") or []):
            if extra:
                lines.append(OCRLine(text=str(extra), confidence=0.5))
        name = data.get("transporter_name_as_printed") or None
        candidates = []
        if name:
            candidates.append({"text": name, "score": round(100 * float(data.get("confidence") or 0), 1),
                               "reasons": [data.get("evidence") or "claude"]})
        return Extraction(
            engine=self.name, image_path=str(image_path), lines=lines,
            transporter_name=name,
            transporter_name_latin=data.get("transporter_name_latin") or None,
            candidates=candidates,
            lr_number=data.get("lr_number") or None,
            script=data.get("script"),
            confidence=float(data.get("confidence") or 0.0),
            meta={
                "model": self.model,
                "is_handwritten": bool(data.get("is_handwritten", False)),
                "consignor": data.get("consignor"), "consignee": data.get("consignee"),
                "evidence": data.get("evidence"),
                "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
            },
        )
