"""Name normalisation for Indian transporter names.

Pipeline:  raw -> unicode fold -> transliterate Indic scripts to Latin ->
           lowercase/ascii -> phonetic folding -> (optional) drop generic words
           -> consonant skeleton.

The goal is that "ॐ ट्रांसपोर्ट", "OM TRANSPORT JBL-101756" and "Om Transports"
all collapse to something comparable.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Script detection + transliteration (indic_transliteration is optional)
# ---------------------------------------------------------------------------
_SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F),
    "bengali":    (0x0980, 0x09FF),
    "gurmukhi":   (0x0A00, 0x0A7F),
    "gujarati":   (0x0A80, 0x0AFF),
    "oriya":      (0x0B00, 0x0B7F),
    "tamil":      (0x0B80, 0x0BFF),
    "telugu":     (0x0C00, 0x0C7F),
    "kannada":    (0x0C80, 0x0CFF),
    "malayalam":  (0x0D00, 0x0D7F),
}


def detect_script(text: str) -> str:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in _SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
        else:
            if ch.isalpha():
                counts["latin"] = counts.get("latin", 0) + 1
    if not counts:
        return "none"
    return max(counts, key=counts.get)


def transliterate_to_latin(text: str) -> str:
    """Indic script -> rough Latin (ITRANS-like). Latin text passes through."""
    script = detect_script(text)
    if script in ("latin", "none"):
        return text
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
    except ImportError:  # pragma: no cover
        return text
    scheme = {
        "devanagari": sanscript.DEVANAGARI, "bengali": sanscript.BENGALI,
        "gurmukhi": sanscript.GURMUKHI, "gujarati": sanscript.GUJARATI,
        "oriya": sanscript.ORIYA, "tamil": sanscript.TAMIL, "telugu": sanscript.TELUGU,
        "kannada": sanscript.KANNADA, "malayalam": sanscript.MALAYALAM,
    }.get(script)
    if scheme is None:
        return text
    # the om ligature is common on Hindi letterheads and has no ITRANS mapping
    text = text.replace("ॐ", " om ").replace("ૐ", " om ")
    text = re.sub(r"(^|\s)(ऊँ|ऊं|ओम्|ओम|ऊ)(?=\s|$)", r"\1 om ", text)   # OCR variants of ॐ
    out = transliterate(text, scheme, sanscript.ITRANS)
    # ITRANS artefacts: anusvara / chandrabindu / nukta markers
    out = out.replace("~N", "n").replace("~n", "n").replace(".n", "n").replace(".N", "n")
    out = out.replace("M", "n")            # anusvara (ITRANS 'M'): trAMsaporT -> trAnsaporT
    out = re.sub(r"RR[iI]", "ri", out)     # vocalic r (ऋ): kRRiShN -> krishn
    out = re.sub(r"LL[iI]", "li", out)
    out = re.sub(r"[\^~.`']", "", out)
    out = _drop_schwa(out)
    return out


def _drop_schwa(text: str) -> str:
    """ITRANS writes an inherent 'a' after every consonant: 'oma TrAnsaporTa'.
    Drop a word-final 'a' after a consonant (Hindi/Marathi/Gujarati pronunciation).
    Long vowels ('A', 'aa') are folded later."""
    words = []
    for w in text.split():
        if len(w) > 2 and w[-1] == "a" and w[-2].lower() not in "aeiou":
            w = w[:-1]
        words.append(w)
    return " ".join(words)


# ---------------------------------------------------------------------------
# Latin-side folding
# ---------------------------------------------------------------------------
_PHONETIC_RULES: list[tuple[str, str]] = [
    (r"ph", "f"), (r"ck", "k"), (r"q", "k"), (r"x", "ks"),
    (r"sh", "s"), (r"chh", "ch"), (r"ch", "c"), (r"c(?!h)", "k"),  # hard 'c' unless 'ch'
    (r"th", "t"), (r"dh", "d"), (r"bh", "b"), (r"gh", "g"), (r"kh", "k"), (r"jh", "j"),
    (r"w", "v"), (r"z", "j"),
    (r"aa+", "a"), (r"ee+", "i"), (r"oo+", "u"), (r"ii+", "i"), (r"uu+", "u"),
    (r"ou", "o"), (r"au", "o"), (r"ai", "e"), (r"ei", "e"),
    (r"(.)\1+", r"\1"),  # collapse doubled letters
]
_PHONETIC_COMPILED = [(re.compile(p), r) for p, r in _PHONETIC_RULES]

# tokens that carry little identity on their own
BUSINESS_WORDS = {
    "transport", "transports", "transporter", "transporters", "transportation", "trans",
    "roadlines", "roadline", "road", "lines", "line", "roadways", "roadway",
    "logistics", "logistic", "logistik", "cargo", "cargos", "carrier", "carriers",
    "movers", "mover", "packers", "parcel", "parcels", "service", "services",
    "daily", "express", "courier", "couriers", "freight", "goods", "carrying",
    "company", "co", "pvt", "ltd", "limited", "private", "ms", "m/s", "enterprise",
    "enterprises", "agency", "agencies", "and", "the", "of", "corporation", "corp",
    "inc", "india", "bharat", "ka", "kum", "kun", "travels", "travel", "tempo", "tempos",
    "lorry", "truck", "trucks", "fleet", "shipping", "distributors", "traders", "trading",
    "forwarders", "forwarding", "clearing", "b2b", "mini", "local",
}
HONORIFICS = {"shree", "shri", "sri", "sree", "shre", "new", "jai", "jay", "maa", "om",
              "sai", "the", "mr", "mrs", "ms", "sh"}

# ' -43978', ' JBL-101756', ' (14625)'
_CODE_SUFFIX = re.compile(r"[\s\-_/#:]*\(?\b[A-Za-z]{0,4}[\-\s]?\d{2,}\)?\s*$")
_PREFIX = re.compile(r"^\s*(b2b|b2c|ms|m/s|m\.s\.|messrs)[\s\-:._]+", re.I)
_B2B_PREFIX = re.compile(r"^\s*b2[bc](?![A-Za-z0-9])", re.I)
# 'SAHAJ TRANSPORT B2B', 'Maa rewa Transport co.B2B', 'Sainath Transport B2B loha mandi':
# the B2B marker and anything after it (a branch / market name) is not on the letterhead
_B2B_MARK = re.compile(r"(?<![A-Za-z0-9])b2[bc](?![A-Za-z0-9])", re.I)
# 'Hindustan Roadlines Route 3', 'Route No 1', 'Route-6': one transporter split into routes
_ROUTE = re.compile(r"[\s\-_/(]*\broute\s*(?:no\.?|number|#)?\s*[-:.]?\s*\d+\)?", re.I)


def _drop_trailing_qualifier(s: str) -> str:
    """'Ganesh Transport Loha Mandi' -> 'Ganesh Transport'.

    On the B2B list the ops team appends the market / branch after the company name.
    Everything after the last business word ('transport', 'road lines', 'carrier' ...) is
    dropped, provided an identity word stays in front of it ('TARANA GOLDEN' has no
    business word and stays as it is)."""
    toks = s.split()
    last = -1
    for i, tok in enumerate(toks):
        norm = normalize_name(tok).split()
        if norm and all(is_generic_token(t) for t in norm):
            last = i
    if last < 0 or last == len(toks) - 1:
        return s
    head = " ".join(toks[: last + 1])
    identity = [t for t in normalize_name(head).split()
                if not is_generic_token(t) and t not in _FOLDED_HONORIFICS]
    return head if identity else s


def clean_system_name(name: str | None) -> str:
    """Strip the bits the ops team appends to transporter names in the system:
    'B2B-' prefix, ' B2B' marker and the branch after it, 'Route 3', trailing codes."""
    if not name or not isinstance(name, str):
        return ""
    s = unicodedata.normalize("NFKC", name).strip()
    b2b = bool(_B2B_PREFIX.match(s))
    s = _PREFIX.sub("", s)
    mark = _B2B_MARK.search(s)
    if mark and mark.start() > 0:
        b2b = True
        s = s[: mark.start()]
    s = re.sub(r"\s+", " ", _ROUTE.sub(" ", s)).strip()
    prev = None
    while prev != s:               # repeatedly strip trailing codes like '-43978'
        prev = s
        s = _CODE_SUFFIX.sub("", s).strip(" -_/.,:")
    if b2b:
        s = _drop_trailing_qualifier(s)
    return s.strip()


def normalize_name(text: str | None) -> str:
    """Lower-case Latin, transliterated, phonetically folded, single-spaced."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = transliterate_to_latin(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = s.replace("&", " and ").replace("m/s", " ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = []
    for tok in s.split():
        if tok.isdigit():
            continue
        for pat, rep in _PHONETIC_COMPILED:
            tok = pat.sub(rep, tok)
        tokens.append(tok)
    return " ".join(tokens)


def _skeleton_token(tok: str) -> str:
    head = tok[0] if tok and tok[0] in "aeiou" else ""
    body = re.sub(r"[aeiou]", "", tok[1:] if head else tok)
    body = re.sub(r"(.)\1+", r"\1", body)
    return head + body


_FOLDED_BUSINESS = {normalize_name(w) for w in BUSINESS_WORDS}
_FOLDED_HONORIFICS = {normalize_name(w) for w in HONORIFICS}
# transliterated Indic spellings keep inner schwas ('transaport', 'lojistiks'):
# compare on the consonant skeleton as well so they are still seen as generic
_SKEL_BUSINESS = {_skeleton_token(w) for w in _FOLDED_BUSINESS if len(w) >= 5}


def is_generic_token(tok: str) -> bool:
    return tok in _FOLDED_BUSINESS or _skeleton_token(tok) in _SKEL_BUSINESS


def core_name(text: str | None) -> str:
    """Identity-bearing tokens only (no 'transport', 'pvt ltd', 'shree'...).

    Falls back gracefully so a name like 'OM TRANSPORT' still yields 'om'."""
    norm = normalize_name(text)
    toks = norm.split()
    strong = [t for t in toks if not is_generic_token(t) and t not in _FOLDED_HONORIFICS]
    if strong:
        return " ".join(strong)
    weak = [t for t in toks if not is_generic_token(t)]
    if weak:
        return " ".join(weak)
    return norm


def skeleton(text: str | None) -> str:
    """Consonant skeleton per token: 'siddhivinayak' -> 'sdvnyk'. Keeps a leading vowel."""
    return " ".join(_skeleton_token(tok) for tok in normalize_name(text).split() if tok)


def initials(text: str | None) -> str:
    return "".join(t[0] for t in core_name(text).split() if t)
