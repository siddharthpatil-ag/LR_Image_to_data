"""Fuzzy comparison between the system transporter name and OCR output."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from rapidfuzz import fuzz

from ..schemas import MatchResult, OCRLine
from .normalize import clean_system_name, core_name, initials, normalize_name, skeleton


@dataclass
class Scored:
    text: str
    score: float
    parts: dict[str, float]


class NameMatcher:
    """Scores names on three views and combines them.

    core      - identity tokens only, token_set_ratio (order-insensitive, so it
                handles 'first last' vs 'last first' and extra branch codes)
    skeleton  - consonant skeleton ratio (tolerates transliteration vowels:
                'samarth' ~ 'samartha', 'shubham' ~ 'subham')
    full      - the whole normalised string, token_set_ratio
    """

    def __init__(self, weights: dict[str, float] | None = None,
                 thresholds: dict[str, float] | None = None):
        self.w = {"core": 0.55, "skeleton": 0.25, "full": 0.20, **(weights or {})}
        self.t = {"match": 85.0, "review": 60.0, **(thresholds or {})}

    # ---- pairwise ------------------------------------------------------------
    def score_pair(self, system_name: str, candidate: str) -> Scored:
        sys_clean = clean_system_name(system_name)
        s_core, c_core = core_name(sys_clean), core_name(candidate)
        s_full, c_full = normalize_name(sys_clean), normalize_name(candidate)
        if not s_full or not c_full:
            return Scored(candidate, 0.0, {"core": 0.0, "skeleton": 0.0, "full": 0.0})

        core = float(fuzz.token_set_ratio(s_core, c_core)) if s_core and c_core else 0.0
        skel = float(fuzz.token_set_ratio(skeleton(s_core), skeleton(c_core))) if s_core and c_core else 0.0
        full = float(fuzz.token_set_ratio(s_full, c_full))

        # token_set_ratio gives 100 when one side is a subset of the other, so the
        # OCR fragment 'Al' would fully match 'ALL BIHAR EXPRESS CARGO MOVERS'.
        # Require the candidate to cover most of the system's identity characters.
        cov = self._coverage(s_core, c_core)
        if cov < 0.5:
            core, skel = min(core, 60.0), min(skel, 60.0)
        elif cov < 0.75:
            core, skel = min(core, 80.0), min(skel, 80.0)

        # short core names ('om', 'nsr') are easy to hit by accident; require the
        # candidate to actually contain that token rather than share letters.
        s_core_compact = s_core.replace(" ", "")
        if s_core and len(s_core_compact) <= 3:
            contained = s_core in c_full.split() or s_core in c_core.split()
            # 'om' alone is also a religious header on many Hindi bilties, so a bare
            # token only earns REVIEW unless the generic words line up too.
            core = (100.0 if full >= 60 else 70.0) if contained else min(core, 40.0)
            skel = core

        # acronym handling: 'NSR' vs 'Nagarjuna Sri Rama ...'
        s_ini, c_ini = initials(sys_clean), initials(candidate)
        c_core_compact = c_core.replace(" ", "")
        if 2 <= len(s_core_compact) <= 4 and s_core_compact == c_ini:
            core = max(core, 90.0)
        if 2 <= len(c_core_compact) <= 4 and c_core_compact == s_ini:
            core = max(core, 90.0)

        score = self.w["core"] * core + self.w["skeleton"] * skel + self.w["full"] * full
        return Scored(candidate, round(score, 1), {"core": core, "skeleton": skel, "full": full})

    @staticmethod
    def _coverage(s_core: str, c_core: str) -> float:
        """Share of system identity characters found (fuzzily) in the candidate."""
        s_toks, c_toks = s_core.split(), c_core.split()
        if not s_toks or not c_toks:
            return 0.0
        c_joined = "".join(c_toks)
        covered = 0
        for t in s_toks:
            if any(fuzz.ratio(t, c) >= 80 for c in c_toks) or (len(t) >= 4 and t in c_joined):
                covered += len(t)
        return covered / max(sum(len(t) for t in s_toks), 1)

    # ---- against a whole OCR result ------------------------------------------
    def best_in_lines(self, system_name: str, lines: Iterable[OCRLine | str]) -> Scored | None:
        """Max score over every OCR line and over windows of adjacent lines
        (letterheads often split 'NITIN ROAD' / 'LINES' across two boxes)."""
        texts = [ln.text if isinstance(ln, OCRLine) else str(ln) for ln in lines]
        texts = [t for t in texts if t and t.strip()]
        if not texts:
            return None
        best: Scored | None = None
        n_sys = max(len(normalize_name(clean_system_name(system_name)).split()), 1)
        for i, t in enumerate(texts):
            cands = [t]
            if i + 1 < len(texts):
                cands.append(t + " " + texts[i + 1])
            if n_sys >= 3 and i + 2 < len(texts):
                cands.append(t + " " + texts[i + 1] + " " + texts[i + 2])
            for c in cands:
                sc = self.score_pair(system_name, c)
                if best is None or sc.score > best.score:
                    best = sc
        return best

    def verdict(self, score: float) -> str:
        if score >= self.t["match"]:
            return "MATCH"
        if score >= self.t["review"]:
            return "REVIEW"
        return "MISMATCH"

    def match(self, system_name: str, extracted_name: str | None,
              lines: Iterable[OCRLine | str] = ()) -> MatchResult:
        if not system_name or not str(system_name).strip():
            return MatchResult(system_name or "", extracted_name, 0.0, "NO_SYSTEM_NAME")
        cand = self.score_pair(system_name, extracted_name) if extracted_name else None
        line_best = self.best_in_lines(system_name, lines)
        if cand is None and line_best is None:
            return MatchResult(system_name, extracted_name, 0.0, "NO_TEXT")
        scores = [s for s in (cand, line_best) if s is not None]
        top = max(scores, key=lambda s: s.score)
        return MatchResult(
            system_name=system_name,
            extracted_name=extracted_name,
            score=top.score,
            verdict=self.verdict(top.score),
            best_ocr_line=line_best.text if line_best else None,
            best_ocr_line_score=line_best.score if line_best else 0.0,
            details={
                "system_clean": clean_system_name(system_name),
                "system_core": core_name(clean_system_name(system_name)),
                "extracted_core": core_name(extracted_name) if extracted_name else None,
                "candidate_score": cand.score if cand else None,
                "candidate_parts": cand.parts if cand else None,
                "line_parts": line_best.parts if line_best else None,
            },
        )
