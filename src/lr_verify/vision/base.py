"""Engine interface: image in, Extraction out."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..schemas import Extraction


class OCREngine(ABC):
    name: str = "base"

    @abstractmethod
    def extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        """Read one LR image.

        hints may contain: state (2-letter), fc, system_name, lr_number.
        Engines must never raise for a bad image: return Extraction(error=...).
        """

    def safe_extract(self, image_path: Path, hints: dict[str, Any] | None = None) -> Extraction:
        try:
            return self.extract(Path(image_path), hints or {})
        except Exception as exc:  # noqa: BLE001
            return Extraction(engine=self.name, image_path=str(image_path), error=f"{type(exc).__name__}: {exc}")
