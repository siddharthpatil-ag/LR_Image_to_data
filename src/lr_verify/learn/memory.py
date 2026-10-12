"""Transporter memory: what the model has learned from human-reviewed LRs.

For every transporter confirmed by a reviewer we remember the fingerprints that
appear on its LR stationery - GST numbers, phone numbers, the names printed on
the letterhead - so the next LR from the same transporter is recognised even
when the name itself is unreadable (Gujarati script, stylised fonts, blur).
Confirmed wrong pairs are remembered as negatives.

Stored as plain JSON in data/knowledge/transporter_memory.json (git tracked).
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from rapidfuzz import fuzz

from ..match.normalize import clean_system_name, core_name, normalize_name

log = logging.getLogger(__name__)

# ULink / AgroStar PAN (consignor on every LR) - never a transporter fingerprint
_OWN_PAN = "AABCU0395"
# transporter-name tokens too generic to be learned as letterhead words
_GENERIC = {"transport", "transports", "logistics", "logistic", "cargo", "roadlines", "road",
            "lines", "carrier", "carriers", "movers", "parcel", "service", "services", "daily",
            "express", "company", "co", "pvt", "ltd", "private", "limited", "for", "the", "and",
            "copy", "consignor", "consignee", "date", "no", "gstin", "gst", "pan", "mob", "ph", "phone"}


# ---------------------------------------------------------------------------
# fingerprint extraction from OCR text
# ---------------------------------------------------------------------------
_GSTIN_LOOSE = re.compile(r"[0-9OIL]{2}[A-Z0-9]{5}[0-9OIL]{4}[A-Z0-9][0-9A-Z]Z[0-9A-Z]")
_DIGIT_FIX = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8"})
_ALPHA_FIX = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"})
_GSTIN_STRICT = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]$")
_PHONE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")


def extract_gstins(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        compact = re.sub(r"[\s\-.:/]", "", line.upper())
        for m in _GSTIN_LOOSE.finditer(compact):
            raw = m.group(0)
            fixed = (raw[:2].translate(_DIGIT_FIX) + raw[2:7].translate(_ALPHA_FIX)
                     + raw[7:11].translate(_DIGIT_FIX) + raw[11:])
            if _GSTIN_STRICT.match(fixed) and _OWN_PAN not in fixed and fixed not in found:
                found.append(fixed)
    return found


def extract_phones(text: str) -> list[str]:
    compact = re.sub(r"(?<=\d)[\s\-](?=\d)", "", text)
    out: list[str] = []
    for m in _PHONE.finditer(compact):
        if m.group(0) not in out:
            out.append(m.group(0))
    return out


_FOREIGN = re.compile(r"\b(consignor|consignee|sender|receiver|ship to|bill to|ulink|agritech|agro ?star)\b", re.I)


def fingerprint_text(ext: Any) -> str:
    """OCR lines that may carry the TRANSPORTER's own GST / phone numbers: everything
    except consignor/consignee rows and the lines sitting right next to those labels
    (where the store's or ULink's numbers are printed)."""
    lines = getattr(ext, "lines", None)
    if not lines:
        return getattr(ext, "full_text", "") if ext is not None else ""
    bands: list[tuple[float, float]] = []
    for ln in lines:
        if _FOREIGN.search(ln.text):
            h = max(ln.height, 12.0)
            bands.append((ln.y0 - 1.5 * h, ln.y1 + 1.5 * h))
    keep = []
    for ln in lines:
        if _FOREIGN.search(ln.text):
            continue
        yc = ln.y_center
        if any(lo <= yc <= hi for lo, hi in bands):
            continue
        keep.append(ln.text)
    return "\n".join(keep)


def letterhead_tokens(names: Iterable[str]) -> set[str]:
    toks: set[str] = set()
    for n in names:
        for t in normalize_name(n).split():
            if len(t) >= 4 and t not in _GENERIC:
                toks.add(t)
    return toks


# ---------------------------------------------------------------------------
# memory
# ---------------------------------------------------------------------------
def memory_key(system_name: str) -> str:
    return normalize_name(clean_system_name(system_name))


MEMORY_VERSION = 2
_LEGACY_B2B = re.compile(r"^(b2[bc] )|( b2[bc]\b.*$)")
_LEGACY_ROUTE = re.compile(r" r[ou]+te( no)?$")


def _legacy_rekey(key: str) -> str:
    """Version-1 key (already normalised) -> version-2 key, for keys that have no
    original system name stored next to them (negatives, reviewed images).
    v2 dropped 'B2B' + the branch after it and 'Route N' from system names."""
    k = key
    had_b2b = bool(_LEGACY_B2B.search(k))
    k = _LEGACY_B2B.sub("", k).strip()
    k = _LEGACY_ROUTE.sub("", k).strip()
    if had_b2b:
        from ..match.normalize import _drop_trailing_qualifier
        k = _drop_trailing_qualifier(k)
    return k or key


class TransporterMemory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, Any] = {"version": MEMORY_VERSION, "transporters": {}, "negatives": {},
                                     "reviewed_images": {}}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if int(self.data.get("version", 1)) < MEMORY_VERSION:
                self._migrate_keys()
                try:                     # persist once, so backups / other readers see v2
                    self.save()
                except OSError as exc:   # read-only location: keep the migrated copy in memory
                    log.warning("could not save migrated memory %s: %s", self.path, exc)

    def _migrate_keys(self) -> None:
        """Re-key the memory after a change to clean_system_name, merging entries that
        now share a key ('B2B-Hindustan Roadlines Route 3' and '... Route No 1' are one
        transporter). Runs in memory on load; written to disk by the next save()."""
        mapping: dict[str, str] = {}
        merged: dict[str, dict[str, Any]] = {}
        for key, e in self.data.get("transporters", {}).items():
            source = (e.get("system_names") or [None])[0] or e.get("display_name") or key
            new = memory_key(source) or key
            mapping[key] = new
            if new not in merged:
                e["display_name"] = clean_system_name(source) or e.get("display_name")
                merged[new] = e
                continue
            t = merged[new]
            for name in e.get("system_names", []):
                if name not in t["system_names"]:
                    t["system_names"].append(name)
            for alias in e.get("aliases", []):
                if alias not in t["aliases"]:
                    t["aliases"].append(alias)
            for kind in ("gstins", "phones", "tokens"):
                for value, n in e.get(kind, {}).items():
                    t[kind][value] = t[kind].get(value, 0) + n
            t["confirmed"] = t.get("confirmed", 0) + e.get("confirmed", 0)
            t["last_confirmed"] = max(filter(None, [t.get("last_confirmed"), e.get("last_confirmed")]),
                                      default=None)
        self.data["transporters"] = merged

        def rekey(k: str) -> str:
            return mapping.get(k) or _legacy_rekey(k)

        negatives: dict[str, dict[str, int]] = {}
        for key, names in self.data.get("negatives", {}).items():
            tgt = negatives.setdefault(rekey(key), {})
            for name, n in names.items():
                tgt[name] = tgt.get(name, 0) + n
        self.data["negatives"] = negatives
        for rec in self.data.get("reviewed_images", {}).values():
            if rec.get("transporter"):
                rec["transporter"] = rekey(rec["transporter"])
        self.data["version"] = MEMORY_VERSION

    # ---- persistence ------------------------------------------------------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")

    @property
    def transporters(self) -> dict[str, dict[str, Any]]:
        return self.data["transporters"]

    def _entry(self, key: str, system_name: str) -> dict[str, Any]:
        e = self.transporters.setdefault(key, {
            "display_name": clean_system_name(system_name), "system_names": [], "aliases": [],
            "gstins": {}, "phones": {}, "tokens": {}, "confirmed": 0, "last_confirmed": None,
        })
        if system_name and system_name not in e["system_names"]:
            e["system_names"].append(system_name)
        return e

    # ---- learning ---------------------------------------------------------
    def learn_match(self, system_name: str, ocr_text: str, read_names: Iterable[str],
                    correct_name: str | None = None, image_id: str | None = None) -> dict[str, Any]:
        """A reviewer confirmed that `system_name` is the transporter on this LR."""
        key = memory_key(system_name)
        if not key:
            return {}
        e = self._entry(key, system_name)
        names = [n for n in read_names if isinstance(n, str) and n.strip()]
        if correct_name:
            names.insert(0, correct_name)
            if e["display_name"].lower() != correct_name.lower() and correct_name not in e["aliases"]:
                e["aliases"].append(correct_name)
        for n in names:
            norm = normalize_name(n)
            if norm and norm != key and n not in e["aliases"] and len(core_name(n)) >= 3:
                e["aliases"].append(n)
        for g in extract_gstins(ocr_text):
            e["gstins"][g] = e["gstins"].get(g, 0) + 1
        for p in extract_phones(ocr_text):
            e["phones"][p] = e["phones"].get(p, 0) + 1
        for t in letterhead_tokens(names):
            e["tokens"][t] = e["tokens"].get(t, 0) + 1
        e["confirmed"] += 1
        e["last_confirmed"] = date.today().isoformat()
        if image_id:
            self.data["reviewed_images"][image_id] = {"verdict": "Match", "transporter": key}
        return e

    def learn_mismatch(self, system_name: str, read_names: Iterable[str],
                       correct_name: str | None = None, image_id: str | None = None) -> None:
        """A reviewer confirmed the LR is NOT from `system_name`."""
        key = memory_key(system_name)
        for n in ([correct_name] if correct_name else []) + list(read_names):
            if isinstance(n, str) and normalize_name(n):
                neg = self.data["negatives"].setdefault(key, {})
                neg[normalize_name(n)] = neg.get(normalize_name(n), 0) + 1
        if image_id:
            self.data["reviewed_images"][image_id] = {"verdict": "Not Match", "transporter": key}

    def record_image(self, image_id: str, verdict: str) -> None:
        self.data["reviewed_images"][image_id] = {"verdict": verdict}

    # ---- lookup -----------------------------------------------------------
    def _fingerprint_index(self) -> dict[str, list[tuple[str, int]]]:
        idx: dict[str, list[tuple[str, int]]] = {}
        for key, e in self.transporters.items():
            for kind in ("gstins", "phones"):
                for value, n in e[kind].items():
                    idx.setdefault(value, []).append((key, n))
        return idx

    def fingerprint_owner(self, ocr_text: str) -> tuple[str, str, str, int] | None:
        """(transporter_key, kind, value, times_seen) for the strongest unambiguous
        fingerprint in the text. times_seen == 1 is weak evidence (could still be a
        store number learned by accident); >= 2 sightings for the same transporter,
        never for another, is strong."""
        idx = self._fingerprint_index()
        best: tuple[int, str, str, str, int] | None = None
        for kind, values in (("gstin", extract_gstins(ocr_text)), ("phone", extract_phones(ocr_text))):
            for v in values:
                owners = idx.get(v, [])
                if len(owners) != 1:            # unknown, or shared between transporters
                    continue
                key, n = owners[0]
                weight = n * (3 if kind == "gstin" else 1)
                if best is None or weight > best[0]:
                    best = (weight, key, kind, v, n)
        return (best[1], best[2], best[3], best[4]) if best else None

    def alias_hit(self, system_name: str, texts: Iterable[str], threshold: float = 85.0) -> tuple[str, str, float] | None:
        """(alias, matching_text, score) if any OCR text matches a learned alias of this transporter."""
        e = self.transporters.get(memory_key(system_name))
        if not e or not e["aliases"]:
            return None
        best: tuple[str, str, float] | None = None
        for alias in e["aliases"]:
            a = normalize_name(alias)
            if not a:
                continue
            for t in texts:
                s = float(fuzz.token_set_ratio(a, normalize_name(t)))
                if s >= threshold and (best is None or s > best[2]):
                    best = (alias, t, s)
        return best

    def is_negative(self, system_name: str, read_name: str | None) -> bool:
        if not read_name:
            return False
        neg = self.data["negatives"].get(memory_key(system_name), {})
        rn, rc = normalize_name(read_name), core_name(read_name)
        return any(fuzz.token_set_ratio(rn, k) >= 90 or (rc and fuzz.token_set_ratio(rc, core_name(k)) >= 90)
                   for k in neg)

    def display_name(self, key: str) -> str:
        e = self.transporters.get(key)
        return e["display_name"] if e else key

    def stats(self) -> dict[str, int]:
        t = self.transporters
        return {
            "transporters": len(t),
            "aliases": sum(len(e["aliases"]) for e in t.values()),
            "gstins": sum(len(e["gstins"]) for e in t.values()),
            "phones": sum(len(e["phones"]) for e in t.values()),
            "negative_pairs": sum(len(v) for v in self.data["negatives"].values()),
            "reviewed_images": len(self.data["reviewed_images"]),
        }
