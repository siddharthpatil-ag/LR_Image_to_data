"""Turn what the vision model wrote into clean values, and score them against the system.

Everything here is plain Python (no model), so it is unit-tested on the laptop.
The model is asked to copy numbers *as written* ("1,250/-", "250=00", "१२५०"); the
normalisation into a float / digit string happens here, in one place we control.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any

# Devanagari, Gujarati, Bengali, Gurmukhi, Telugu, Kannada, Tamil, Malayalam digits -> ASCII
_INDIC_ZEROS = (0x0966, 0x0AE6, 0x09E6, 0x0A66, 0x0C66, 0x0CE6, 0x0BE6, 0x0D66)
_DIGIT_MAP = {zero + i: str(i) for zero in _INDIC_ZEROS for i in range(10)}


def ascii_digits(text: Any) -> str:
    if text is None:
        return ""
    return str(text).translate(_DIGIT_MAP)


# ---- model answer -----------------------------------------------------------
def is_degenerate(text: str) -> bool:
    """Qwen in fp16 on a T4 sometimes overflows and answers '!!!!!!' (or nothing)."""
    body = re.sub(r"\s", "", text or "")
    return not body or body.count("!") > 0.5 * len(body)


def parse_json_answer(text: str) -> dict[str, Any] | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.S)
    for candidate in (text, *(m.group(0) for m in [re.search(r"\{.*\}", text, flags=re.S)] if m)):
        try:
            data = json.loads(candidate)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            continue
    return _salvage(text)


_SCALAR = re.compile(r'"(\w+)"\s*:\s*(null|true|false|-?\d+(?:\.\d+)?|"((?:[^"\\]|\\.)*)")')


def _salvage(text: str) -> dict[str, Any] | None:
    """Keep the fields of a truncated / slightly malformed JSON answer."""
    data: dict[str, Any] = {}
    for m in _SCALAR.finditer(text):
        key, raw, string = m.group(1), m.group(2), m.group(3)
        if string is not None:
            data[key] = string
        elif raw == "null":
            data[key] = None
        elif raw in ("true", "false"):
            data[key] = raw == "true"
        else:
            data[key] = float(raw)
    if not data:
        return None
    data["_salvaged"] = True
    return data


# ---- values -----------------------------------------------------------------
_PAISE = re.compile(r"^(\d+)\s*[=\-:]\s*(\d{2})$")        # "250=00", "250-00", "250:00"


def parse_amount(value: Any) -> float | None:
    """'1,250/-' -> 1250.0 ; 'Rs. 1250.00' -> 1250.0 ; '250=00' -> 250.0 ; '१२५०' -> 1250.0"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = ascii_digits(value).strip()
    text = re.sub(r"(?i)\b(rs|inr|rupees?)\b\.?|₹|/-+$|/=$|=/$", " ", text)
    m = re.fullmatch(r"\s*(\d[\d,]*)\s+(\d{2})\s*", text)      # LR "Rs | P" columns: "740 00" = 740.00
    if m:
        return float(f"{m.group(1).replace(',', '')}.{m.group(2)}")
    text = re.sub(r"(?<=\d)[,\s](?=\d)", "", text).strip(" .-=/")
    m = _PAISE.match(text)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    m = re.search(r"\d+(?:\.\d{1,2})?", text)
    return float(m.group(0)) if m else None


def parse_count(value: Any) -> int | None:
    amount = parse_amount(value)
    return int(amount) if amount is not None and amount == int(amount) else None


def norm_lr(value: Any) -> str:
    """Upper-case letters and digits only: ' gr no. 0123/A ' -> 'GRNO0123A'."""
    return re.sub(r"[^0-9A-Z]", "", ascii_digits(value).upper())


# AgroStar / ULink package and invoice codes ('UIMHP2-27-7743'): printed on our own invoice and in
# chat screenshots, never an LR number (2026-10-29 run: 8B returned one from a WhatsApp screenshot;
# the system also holds them in lr_number, e.g. 'UICTR1-27-4430')
_OWN_CODE = re.compile(r"UI[A-Z]{3}\d{1,2}\s*-?\s*\d{2}\s*-?\s*\d{3,}")


def is_own_code(value: Any) -> bool:
    return bool(value) and bool(_OWN_CODE.search(ascii_digits(value).upper()))


def lr_digits(value: Any) -> str:
    """The longest run of digits (system values like 'Nitin Road Lines -43978' -> '43978')."""
    runs = re.findall(r"\d+", ascii_digits(value))
    return max(runs, key=len).lstrip("0") if runs else ""


_DATE_FORMATS = ("%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%d-%m-%y", "%d.%m.%Y", "%d.%m.%y",
                 "%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%d %b %y")


def parse_date(value: Any) -> date | None:
    if not value:
        return None
    text = re.sub(r"\s+", " ", ascii_digits(value).strip().replace("\\", "/"))
    text = re.sub(r"\s*([/.-])\s*", r"\1", text)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---- one reading, cleaned ---------------------------------------------------
FIELD_KEYS = ("lr_number", "lr_date", "boxes", "freight", "other_charges", "total_amount",
              "payment_type", "consignor", "consignee", "transporter_name")


def clean_reading(data: dict[str, Any] | None) -> dict[str, Any]:
    """Model JSON -> typed values the report and the scoring use."""
    data = data or {}
    lr_raw = data.get("lr_number")
    own_code = is_own_code(lr_raw)
    if own_code:
        lr_raw = None
    out: dict[str, Any] = {
        "is_lorry_receipt": data.get("is_lorry_receipt"),
        "lr_number_raw": lr_raw,
        "lr_number": norm_lr(lr_raw) or None,
        "own_code_as_lr": own_code,
        "lr_date_raw": data.get("lr_date"),
        "lr_date": parse_date(data.get("lr_date")),
        "boxes": parse_count(data.get("boxes")),
        "freight": parse_amount(data.get("freight")),
        "other_charges": parse_amount(data.get("other_charges")),
        "total_amount_raw": data.get("total_amount"),
        "total_amount": parse_amount(data.get("total_amount")),
        "amount_in_words": data.get("amount_in_words"),
        "payment_type": (str(data.get("payment_type") or "").lower() or None),
        "lr_number_handwritten": data.get("lr_number_handwritten"),
        "amount_handwritten": data.get("amount_handwritten"),
        "consignor": data.get("consignor"),
        "consignee": data.get("consignee"),
        "transporter_name": data.get("transporter_name"),
        "confidence": parse_amount(data.get("confidence")),
        "salvaged": bool(data.get("_salvaged")),
    }
    # the amount on the LR: the total, else the freight when no total is written
    out["lr_amount"] = out["total_amount"] if out["total_amount"] is not None else out["freight"]
    # arithmetic self-check: freight + other charges == total (when all three are present)
    f, o, t = out["freight"], out["other_charges"], out["total_amount"]
    out["sum_check"] = None if None in (f, t) else abs((f + (o or 0)) - t) <= 1
    return out


# ---- scoring against the system (bake-off only; v2 matching comes later) ----
def score_lr(read: Any, system: Any) -> str:
    """exact | digits | short (system = last digits) | short_close | close (one digit off) | wrong | not_read | no_system

    System values look like '16868', 'GNT/5802', 'BLY95445-3', 'FOUR WAY TRANS 101923' or
    only a transporter name ('Maharaj Transport' = no LR number in the system)."""
    sys_norm, sys_digits = norm_lr(system), lr_digits(system)
    if not sys_digits or is_own_code(system):
        return "no_system"
    if not norm_lr(read):
        return "not_read"
    if norm_lr(read) == sys_norm:
        return "exact"
    read_digits = lr_digits(read)
    if read_digits and read_digits == sys_digits:
        return "digits"
    # the ground team enters only the last 4 (or 2) digits of a 6-7 digit LR number, often with the
    # transporter name ('4287', 'Meena 42'): system digits = the end of the photo number is a match
    if read_digits and len(sys_digits) >= 2 and len(read_digits) > len(sys_digits):
        tail = read_digits[-len(sys_digits):]
        if tail == sys_digits:
            return "short"
        if len(sys_digits) >= 4 and _edit_distance(tail, sys_digits) == 1:
            return "short_close"
    if read_digits and sys_digits and _edit_distance(read_digits, sys_digits) == 1:
        return "close"
    return "wrong"


def score_amount(reading: dict[str, Any], system_amount: Any, tolerance: float = 1.0) -> str:
    """equal (the LR amount) | in_lr (freight or total on the LR) | differs | not_read | no_system"""
    try:
        target = float(system_amount)
    except (TypeError, ValueError):
        return "no_system"
    if target != target or target <= 0:           # NaN / zero
        return "no_system"
    if reading.get("lr_amount") is None:
        return "not_read"
    if abs(reading["lr_amount"] - target) <= tolerance:
        return "equal"
    for key in ("freight", "total_amount"):
        if reading.get(key) is not None and abs(reading[key] - target) <= tolerance:
            return "in_lr"
    return "differs"


# ---- final reading: main model + fallback ------------------------------------
def needs_fallback(rd: dict[str, Any], below_confidence: float | None = None) -> bool:
    """Main model left the LR number or the amount empty on something that may be an LR,
    or rated its own answer below `below_confidence` (the 8B says 0.95 on almost every photo;
    lower than that it was wrong on 4 of 4 scored LRs in the 2026-10-27 bake-off)."""
    if rd.get("is_lorry_receipt") is False:
        return False
    if not rd.get("lr_number") or rd.get("lr_amount") is None:
        return True
    conf = rd.get("confidence")
    return below_confidence is not None and conf is not None and conf < below_confidence


def merge_readings(main: dict[str, Any], fallback: dict[str, Any] | None,
                   main_name: str = "main", fallback_name: str = "fallback") -> dict[str, Any]:
    """Final reading = the main model's, with empty LR number / amount taken from the fallback.

    Adds:
      lr_source / amount_source : which model the value came from
      lr_confidence     : agreed (both models read the same digits) | disagree (both read, different
                          digits: check the photo) | single read | not read
      amount_confidence : sum checked (freight + charges = total on the LR) | agreed | disagree |
                          single read | not read
    """
    final = dict(main)
    fb = fallback or {}
    final["lr_source"] = main_name if main.get("lr_number") else None
    final["amount_source"] = main_name if main.get("lr_amount") is not None else None
    if not main.get("lr_number") and fb.get("lr_number"):
        final.update(lr_number=fb["lr_number"], lr_number_raw=fb.get("lr_number_raw"))
        final["lr_source"] = fallback_name
    if main.get("lr_amount") is None and fb.get("lr_amount") is not None:
        for key in ("lr_amount", "total_amount", "total_amount_raw", "freight", "other_charges", "sum_check"):
            final[key] = fb.get(key)
        final["amount_source"] = fallback_name
    if fb.get("is_lorry_receipt") is False and not final.get("lr_number") and final.get("lr_amount") is None:
        final["is_lorry_receipt"] = False                      # main read nothing, fallback says no LR

    both_lr = main.get("lr_number") and fb.get("lr_number")
    if both_lr and lr_digits(main["lr_number"]) == lr_digits(fb["lr_number"]):
        final["lr_confidence"] = "agreed"
    elif both_lr:
        final["lr_confidence"] = "disagree"
    else:
        final["lr_confidence"] = "single read" if final.get("lr_number") else "not read"

    amt = final.get("lr_amount")
    if amt is None:
        final["amount_confidence"] = "not read"
    elif final.get("sum_check"):
        final["amount_confidence"] = "sum checked"
    elif main.get("lr_amount") is not None and fb.get("lr_amount") is not None:
        final["amount_confidence"] = "agreed" if abs(main["lr_amount"] - fb["lr_amount"]) <= 1 else "disagree"
    else:
        final["amount_confidence"] = "single read"
    return final


def prefer_system_match(final: dict[str, Any], fallback: dict[str, Any] | None, fallback_name: str,
                        system_lr: Any, system_amounts: list[Any]) -> dict[str, Any]:
    """When the two models disagree and the fallback's value equals the system, take the fallback's:
    two independent sources agree (2026-10-28: 8B read 4064 / 8600, the 4B read 9793 / 860 = system)."""
    fb = fallback or {}
    if final.get("lr_confidence") == "disagree" and fb.get("lr_number") \
            and lr_digits(fb["lr_number"]) and lr_digits(fb["lr_number"]) == lr_digits(system_lr):
        final.update(lr_number=fb["lr_number"], lr_number_raw=fb.get("lr_number_raw"),
                     lr_source=fallback_name, lr_confidence="fallback = system")
    amounts = [a for a in (parse_amount(v) for v in system_amounts) if a is not None and a == a]
    if final.get("amount_confidence") == "disagree" and fb.get("lr_amount") is not None \
            and any(abs(fb["lr_amount"] - a) <= 1 for a in amounts):
        for key in ("lr_amount", "total_amount", "total_amount_raw", "freight", "other_charges", "sum_check"):
            final[key] = fb.get(key)
        final.update(amount_source=fallback_name, amount_confidence="fallback = system")
    return final
