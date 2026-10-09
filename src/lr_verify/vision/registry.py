"""Engine factory."""
from __future__ import annotations

from ..config import Settings
from .base import OCREngine


def get_engine(name: str, settings: Settings) -> OCREngine:
    name = (name or "easyocr").lower()
    if name == "easyocr":
        from .easyocr_engine import EasyOCREngine
        return EasyOCREngine(settings)
    if name == "claude":
        from .claude_engine import ClaudeVisionEngine
        return ClaudeVisionEngine(settings)
    raise ValueError(f"unknown OCR engine '{name}' (expected easyocr | claude | cascade)")
