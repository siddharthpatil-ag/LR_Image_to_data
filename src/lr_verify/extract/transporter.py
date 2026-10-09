"""Pick the transporter letterhead out of raw OCR lines.

An LR carries many company names (consignor = ULink/AgroStar, consignee = the
retailer, branches, GST holders...). The transporter is almost always the
letterhead: large text, near the top, often containing a transport keyword, and
sometimes repeated at the bottom as 'For <NAME>'.
"""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from ..match.normalize import is_generic_token, normalize_name, transliterate_to_latin
from ..schemas import Extraction, OCRLine

_TRANSPORT_KEYWORDS = {
    "transport", "transports", "transporter", "trans", "roadlines", "roadline", "road",
    "lines", "roadways", "logistics", "logistic", "cargo", "carrier", "carriers",
    "movers", "parcel", "freight", "courier", "express", "goods", "carrying",
    "daily", "service", "services", "tempo", "travels", "packers",
}
_FOLDED_KEYWORDS = {normalize_name(k) for k in _TRANSPORT_KEYWORDS}

# lines that are definitely NOT the transporter
_BLOCKLIST = re.compile(
    r"\b(consignor|consignee|sender|receiver|shipper|from|to|branch|address|mobile|mob|phone|ph|"
    r"gst|gstin|pan|date|dt|no|lr|g\.?c|invoice|inv|bill|weight|freight|total|amount|rs|"
    r"copy|owner|risk|jurisdiction|subject|signature|clerk|booking|booked|description|"
    r"said to contain|qty|kg|value|charges|paid|topay|to pay|declared|e-?way|waybills?|"
    r"ulink|agritech|agrostar|agro ?star|private limited|track your shipment|head ?office)\b",
    re.I,
)
_FOR_PATTERN = re.compile(r"^\s*for[\s,:\-.]+(.+)$", re.I)
# OCR often glues the signature prefix to the name: 'FOTBHAVNAGAR', 'ForNitin'
_FOR_GLUED = re.compile(r"^(?i:for|fot|fol)(?=[A-Z][A-Za-z]{3,})(.+)$")
_FOR_GLUED_WORDS = {"forwarders", "forwarding", "fortune", "forest", "format", "formal", "fortress"}
_DIGIT_HEAVY = re.compile(r"\d")
# address / contact lines: 'C/29 Transport Nagar, Jabalpur', 'Opp. PNB Bank, Aslali'
_ADDRESS = re.compile(
    r"\b(nagar|bhawan|bhavan|opp|near|behind|estate|complex|floor|office|h\.?o\.?|gali|mandir|"
    r"chowk|market|dist|pin|road no|plot|sector|colony|station|street|lane|marg|pune|jabalpur|"
    r"ahmedabad|hyderabad|guntur|bangalore|bengaluru|mumbai|indore|lucknow|delhi|jaipur|raipur|"
    r"patna|surat|rajkot|nashik|nagpur|bhopal|agra|kanpur|vijayawada|ballari|bellary|hubli)\b",
    re.I,
)
# labels printed by AgroStar's own invoice that may be visible under the LR
_INVOICE_LABEL = re.compile(r"^\s*(transporter|invoice (number|date)|place of supply|pan no)\b", re.I)


@dataclass
class Candidate:
    text: str
    score: float
    reasons: list[str]


class TransporterExtractor:
    def __init__(self, top_region_frac: float = 0.35, min_chars: int = 3,
                 max_chars: int = 70, top_k: int = 5):
        self.top_region_frac = top_region_frac
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.top_k = top_k

    # ---- feature helpers -------------------------------------------------
    @staticmethod
    def _has_keyword(text: str) -> bool:
        latin = normalize_name(transliterate_to_latin(text))
        toks = set(latin.split())
        return bool(toks & _FOLDED_KEYWORDS)

    @staticmethod
    def _only_generic(text: str) -> bool:
        toks = normalize_name(text).split()
        return bool(toks) and all(is_generic_token(t) or t in _FOLDED_KEYWORDS for t in toks)

    @staticmethod
    def _clean(text: str) -> str:
        t = re.sub(r"\s+", " ", text).strip(" .,:;-_|/\\'\"")
        m = _FOR_PATTERN.match(t)
        if m:
            return m.group(1).strip(" .,:;-_")
        m = _FOR_GLUED.match(t)
        if m and t.split()[0].lower() not in _FOR_GLUED_WORDS:
            return m.group(1).strip(" .,:;-_")
        return t

    @staticmethod
    def is_foreign_line(text: str) -> bool:
        """True for lines that must never be treated as the transporter: AgroStar's
        invoice labels and consignor/consignee rows (they can legitimately contain the
        system transporter name or a store name)."""
        return bool(_INVOICE_LABEL.search(text) or re.search(
            r"\b(consignor|consignee|sender|receiver|ulink|agritech|agrostar|agro ?star)\b", text, re.I))

    # ---- main ---------------------------------------------------------------
    def rank(self, extraction: Extraction) -> list[Candidate]:
        lines = [ln for ln in extraction.lines if ln.text and ln.text.strip()]
        if not lines:
            return []
        heights = [ln.height for ln in lines if ln.height > 0]
        med_h = statistics.median(heights) if heights else 1.0
        img_h = extraction.image_h or max((ln.y1 for ln in lines), default=1.0) or 1.0

        cands: list[Candidate] = []
        for ln in lines:
            raw = ln.text.strip()
            if _INVOICE_LABEL.search(raw):
                continue
            text = self._clean(raw)
            base = re.sub(r"\s+", " ", raw).strip(" .,:;-_|/\\'\"")
            is_for = text != base and len(text) >= self.min_chars
            if not (self.min_chars <= len(text) <= self.max_chars):
                continue
            digits = len(_DIGIT_HEAVY.findall(text))
            if digits / max(len(text), 1) > 0.3:
                continue
            if _BLOCKLIST.search(text) and not is_for:
                continue
            if self._only_generic(text):
                continue
            letters = sum(ch.isalpha() for ch in text)
            if letters < self.min_chars:
                continue

            score, reasons = 0.0, []
            rel_h = float(ln.height / med_h) if med_h else 1.0
            if rel_h >= 1.3:
                bonus = min((rel_h - 1.0) * 25, 45)
                score += bonus
                reasons.append(f"large text x{rel_h:.1f}")
            if _ADDRESS.search(text) or text.count(",") >= 2:
                score -= 40
                reasons.append("looks like an address")
            if (ln.y_center / img_h) <= self.top_region_frac:
                score += 25
                reasons.append("top region")
            if self._has_keyword(text):
                score += 30
                reasons.append("transport keyword")
            if is_for:
                score += 35
                reasons.append("'For <name>' signature line")
            if ln.confidence >= 0.6:
                score += 5
            elif ln.confidence < 0.4:                 # garbled read ('NIIIN IOAD LINIS')
                score -= 15
                reasons.append("low ocr confidence")
            score += min(len(text), 30) / 6          # slight preference for fuller names
            if score <= 0:
                continue
            cands.append(Candidate(text=text, score=float(round(score, 1)), reasons=reasons))

        # merge duplicates (letterhead + 'For NAME' line) keeping the best score
        merged: dict[str, Candidate] = {}
        for c in cands:
            key = normalize_name(c.text)
            if not key:
                continue
            if key not in merged or c.score > merged[key].score:
                merged[key] = c
        ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        return ranked[: self.top_k]

    def apply(self, extraction: Extraction) -> Extraction:
        """Fill transporter_name / candidates on an engine result that has none."""
        ranked = self.rank(extraction)
        extraction.candidates = [c.__dict__ for c in ranked]
        if ranked and not extraction.transporter_name:
            extraction.transporter_name = ranked[0].text
            extraction.transporter_name_latin = transliterate_to_latin(ranked[0].text)
            extraction.confidence = extraction.confidence or min(ranked[0].score / 100.0, 0.95)
        return extraction
