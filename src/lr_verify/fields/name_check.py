"""v2 transporter check: the transporter name on the LR photo vs the transporter entered in the system.

    Name check : match | close | different | not read | no system name

The 8B already returns `transporter_name` (prompt v4); this module only compares. It reuses the v1
pieces: NameMatcher (core / skeleton / full fuzzy score, handles 'B2B-', branch codes, Hindi script),
the transporter memory learned from v1 reviews (confirmed aliases count as a match, confirmed
negatives as different) and config/photo_transporter_names.csv (hand-checked photo spellings ->
the name to use; blank = junk reading).
"""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)

# the model sometimes gives the consignor (us) or the e-way-bill heading instead of the transporter
_NOT_A_TRANSPORTER = re.compile(r"agro\s*star|u\s*link|unnati|agritech|tax\s*invoice|e[\s-]*way\s*bill",
                                re.IGNORECASE)


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None", "null")


def load_name_map(path: Path | None) -> dict[str, str]:
    """{lower-case photo spelling: final name ('' = junk)} from photo_transporter_names.csv."""
    if not path or not Path(path).exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {(r.get("auto_name") or "").strip().lower(): (r.get("final_name") or "").strip()
                for r in csv.DictReader(fh) if (r.get("auto_name") or "").strip()}


class NameChecker:
    def __init__(self, settings=None, matcher=None, memory=None, name_map: dict[str, str] | None = None,
                 reviews=None):
        get = (lambda k, d: settings.get(k, d)) if settings is not None else (lambda k, d: d)  # noqa: E731
        if matcher is None:
            from ..match.fuzzy import NameMatcher
            matcher = NameMatcher(weights=get("matching.weights", None))
        self.matcher = matcher
        self.match_at = float(get("fields.match.name_match_score", 85))
        self.close_at = float(get("fields.match.name_close_score", 60))
        if memory is None and settings is not None:
            try:
                from ..learn.memory import TransporterMemory
                memory = TransporterMemory(settings.path("paths.knowledge_dir") / "transporter_memory.json")
            except Exception as exc:  # noqa: BLE001  - the check works without the v1 memory
                log.info("transporter memory not loaded: %s", exc)
        self.memory = memory
        if name_map is None and settings is not None:
            name_map = load_name_map(Path(settings.root) / "config" / "photo_transporter_names.csv")
        # learned from ground-team reviews (fields/review.py); hand-checked config entries win
        self.reviews = reviews
        self.name_map = {**(reviews.name_map if reviews is not None else {}), **(name_map or {})}

    def photo_name(self, raw: Any) -> str | None:
        """The photo name to compare: hand-mapped spelling, or None when it is not a transporter."""
        if _blank(raw):
            return None
        name = re.sub(r"\s+", " ", str(raw)).strip(" .,-")
        mapped = self.name_map.get(name.lower())
        if mapped is not None:
            name = mapped
        if not name or _NOT_A_TRANSPORTER.search(name) or len(re.sub(r"[^A-Za-zऀ-෿]", "", name)) < 3:
            return None
        return name

    def check(self, photo_raw: Any, system_name: Any) -> tuple[str, float | None, str | None]:
        """(verdict, score 0-100, photo name used)."""
        name = self.photo_name(photo_raw)
        if name is None:
            return "not read", None, None
        if _blank(system_name):
            return "no system name", None, name
        system = str(system_name)
        if self.reviews is not None and self.reviews.is_alias(system, name):
            return "match", 100.0, name
        if self.memory is not None:
            if self.memory.is_negative(system, name):
                return "different", 0.0, name
            hit = self.memory.alias_hit(system, [name], threshold=self.match_at)
            if hit:
                return "match", round(hit[2], 1), name
        score = self.matcher.score_pair(system, name).score
        if score >= self.match_at:
            return "match", score, name
        if score >= self.close_at:
            return "close", score, name
        return "different", score, name
