"""Engine factory."""
from __future__ import annotations

from ..config import Settings
from .base import OCREngine

ENGINES = ("easyocr", "surya", "paddle", "qwen_vl", "claude")


def get_engine(name: str, settings: Settings) -> OCREngine:
    name = (name or "easyocr").lower()
    if name == "easyocr":
        from .easyocr_engine import EasyOCREngine
        return EasyOCREngine(settings)
    if name == "surya":
        from .surya_engine import SuryaEngine
        return SuryaEngine(settings)
    if name == "paddle":
        from .paddle_engine import PaddleEngine
        return PaddleEngine(settings)
    if name == "qwen_vl":
        from .qwen_vl_engine import QwenVLEngine
        return QwenVLEngine(settings)
    if name == "claude":
        from .claude_engine import ClaudeVisionEngine
        return ClaudeVisionEngine(settings)
    raise ValueError(f"unknown OCR engine '{name}' (expected one of {', '.join(ENGINES)} | cascade)")
