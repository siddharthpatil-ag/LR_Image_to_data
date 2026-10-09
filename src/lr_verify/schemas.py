"""Typed records passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class OCRLine:
    """One text line detected by an OCR engine, with its bounding box."""
    text: str
    confidence: float
    # axis-aligned box in pixel coords of the (possibly resized) image
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 0.0)

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class Extraction:
    """What an engine believes about one LR image."""
    engine: str
    image_path: str
    lines: list[OCRLine] = field(default_factory=list)
    # best guess for the transporter letterhead (as printed, any script)
    transporter_name: str | None = None
    # latin transliteration / translation of the name (if the engine provides it)
    transporter_name_latin: str | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    lr_number: str | None = None
    script: str | None = None
    confidence: float | None = None
    image_w: int = 0
    image_h: int = 0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Extraction":
        lines = [OCRLine(**ln) for ln in d.get("lines", [])]
        kwargs = {k: v for k, v in d.items() if k != "lines"}
        return cls(lines=lines, **kwargs)

    @property
    def full_text(self) -> str:
        return "\n".join(ln.text for ln in self.lines)


@dataclass
class MatchResult:
    system_name: str
    extracted_name: str | None
    score: float
    verdict: str                      # MATCH | REVIEW | MISMATCH | NO_TEXT | ERROR
    best_ocr_line: str | None = None
    best_ocr_line_score: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
