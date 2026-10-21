"""Read a reviewed workbook back into structured feedback.

The workbook is the one `lr-verify run` writes, after the ops team fills the
`Human Verdict` dropdown (and optionally `Correct Transporter Name`). Older
workbooks where reviewers typed free text into `Remarks` are parsed with a few
keyword rules.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

HUMAN_VERDICTS = ["Match", "Not Match", "Not an LR", "No name on LR", "Private vehicle"]
VERDICT_COL = "Human Verdict"
CORRECT_NAME_COL = "Correct Transporter Name"
NOTE_COL = "Reviewer Note"


@dataclass
class Feedback:
    package_code: str
    manifest_id: int | None
    system_name: str
    human_verdict: str                 # one of HUMAN_VERDICTS
    correct_name: str | None
    note: str | None
    model_verdict: str | None
    model_score: float | None
    model_read_name: str | None
    image_path: str | None


def parse_free_text(text: str | None) -> str | None:
    """Map a reviewer's free-text remark to a HUMAN_VERDICTS value (None = unreviewed)."""
    if not isinstance(text, str) or not text.strip():
        return None
    t = " ".join(text.lower().split())
    if re.search(r"private vehicle", t):
        return "Private vehicle"
    if re.search(r"not an lr|not a lr|not lr", t):
        return "Not an LR"
    if re.search(r"(no|doesn.?t have|does not have|without)\s+(a\s+)?name", t):
        return "No name on LR"
    affirms = re.search(r"\b(it.?s|its|is|name is)\s+(a\s+)?match\b", t)
    if re.search(r"\bnot a match|mis ?match|not matched|no match|wrong\b", t) and not affirms:
        return "Not Match"
    if re.search(r"\bmatch(ed)?\b", t) and "need human review" not in t:
        return "Match"
    return None


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def _read_review_rows(path: Path, sheet: str | None) -> pd.DataFrame:
    """All package rows of a review workbook: the state sheets of a current workbook
    (everything except Summary) or the single 'Packages' sheet of an older one."""
    if path.suffix.lower() not in {".xlsx", ".xls"}:
        return pd.read_csv(path)
    if sheet:
        return pd.read_excel(path, sheet_name=sheet)
    sheets = pd.read_excel(path, sheet_name=None)
    parts = [df for name, df in sheets.items()
             if name.strip().lower() != "summary" and _col(df, "Package Code", "package_code")]
    if not parts:
        raise ValueError(f"{path.name}: no sheet with a 'Package Code' column")
    return pd.concat(parts, ignore_index=True)


def parse_feedback_workbook(path: str | Path, sheet: str | None = None) -> list[Feedback]:
    path = Path(path)
    df = _read_review_rows(path, sheet)
    c_pkg = _col(df, "Package Code", "package_code")
    c_man = _col(df, "Manifest ID", "manifest_id")
    c_sys = _col(df, "Transporter (System)", "transport_name")
    c_hv = _col(df, VERDICT_COL, "human_verdict")
    c_rem = _col(df, "Remarks", "remarks")
    c_name = _col(df, CORRECT_NAME_COL, "correct_name")
    c_note = _col(df, NOTE_COL, "reviewer_note")
    c_mv = _col(df, "Verdict", "verdict")
    c_ms = _col(df, "Match Score", "match_score")
    c_read = _col(df, "Transporter on LR (English)", "Transporter on LR Image", "lr_transporter_name")
    c_img = _col(df, "Local Image", "image_path")
    if not c_pkg or not c_sys:
        raise ValueError(f"{path.name}: need 'Package Code' and 'Transporter (System)' columns")

    out: list[Feedback] = []
    for _, r in df.iterrows():
        hv = None
        if c_hv and isinstance(r[c_hv], str) and r[c_hv].strip():
            hv = r[c_hv].strip()
            if hv not in HUMAN_VERDICTS:          # tolerate typos / lower case
                hv = parse_free_text(hv)
        elif c_rem and isinstance(r[c_rem], str):
            remark = r[c_rem].strip()
            if remark.startswith("Need Human Review"):
                hv = None                                   # untouched review row: no feedback
            elif remark in {"Matched", "Not Matched"}:
                # reviewer went through the sheet and left the model's remark: agreement
                hv = {"Matched": "Match", "Not Matched": "Not Match"}[remark]
            else:
                hv = parse_free_text(remark)
        if hv is None:
            continue
        name = r[c_name] if c_name and isinstance(r[c_name], str) and r[c_name].strip() else None
        out.append(Feedback(
            package_code=str(r[c_pkg]).strip(),
            manifest_id=int(r[c_man]) if c_man and pd.notna(r[c_man]) else None,
            system_name=str(r[c_sys]).strip() if pd.notna(r[c_sys]) else "",
            human_verdict=hv,
            correct_name=name.strip() if name else None,
            note=str(r[c_note]).strip() if c_note and pd.notna(r[c_note]) else
                 (str(r[c_rem]).strip() if c_rem and pd.notna(r[c_rem]) else None),
            model_verdict=str(r[c_mv]) if c_mv and pd.notna(r[c_mv]) else None,
            model_score=float(r[c_ms]) if c_ms and pd.notna(r[c_ms]) else None,
            model_read_name=str(r[c_read]) if c_read and pd.notna(r[c_read]) else None,
            image_path=str(r[c_img]) if c_img and pd.notna(r[c_img]) else None,
        ))
    log.info("%s: %d reviewed rows (%s)", path.name, len(out),
             pd.Series([f.human_verdict for f in out]).value_counts().to_dict() if out else {})
    return out
