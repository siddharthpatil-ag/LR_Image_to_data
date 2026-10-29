"""The ground-team workbook: only what a reviewer needs, one plain reason per LR.

    LR_check_<date>.xlsx
      Summary    - actions per state / FC
      LR check   - one row per LR (manifest): packages, LR no and amount on the photo vs system,
                   Action + Reason, photo link, columns for the reviewer's correction
      Packages   - one row per package -> its manifest, LR and Action (look up any package)
      How to use - what each Action means

The full model detail stays in lr_v2_fields_<stamp>.xlsx (for tuning, not for the field).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .match import ACTIONS, REVIEW_COLUMNS

FILLS = {"Re-upload photo": "F4B6B6", "Check LR number": "F8CBAD", "Check amount": "FFE699",
         "Fill LR number": "BDD7EE", "Review": "E2EFDA"}


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None")


def _rs(v: Any) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"Rs {f:,.0f}" if f == int(f) else f"Rs {f:,.2f}"


def reason(r: pd.Series) -> str:
    """One sentence a reviewer can act on."""
    act, photo, lr, amt = r["Action"], r["Photo check"], r["LR No check"], str(r["Amount check"])
    p_lr, s_lr, n = r["Photo LR No"], r["System LR No"], int(r.get("Manifests on this LR") or 1)
    diff = r.get("Difference (Rs)")
    group = n > 1 and not _blank(r.get("Group Freight"))
    ref_name = f"freight of the {n} manifests on this LR" if group else "system freight"
    ref = r.get("Group Freight") if group else (r["System Freight"] if not _blank(r["System Freight"])
                                                else r["System CN"])
    if photo == "not an LR":
        return "Photo is not an LR (invoice / other document) - upload the LR"
    if photo == "photo missing":
        return "LR photo could not be downloaded - upload it again"
    if photo == "unreadable":
        return "Nothing readable on the photo (blurred / cut / dark) - upload a clear LR photo"
    if act == "Check LR number":
        return f"LR number on photo {p_lr} does not match system {s_lr}"
    if act == "Check amount":
        word = "higher" if (diff or 0) > 0 else "lower"
        extra = " - LR may cover other manifests" if "x system" in amt else ""
        if lr == "one digit off":
            extra += f"; LR number also differs by one digit (photo {p_lr}, system {s_lr})"
        return f"LR amount {_rs(r['Photo LR Amount'])} is {_rs(abs(diff or 0))} {word} than {ref_name} {_rs(ref)}{extra}"
    if act == "Fill LR number":
        return f"No LR number in system - photo shows {p_lr}"
    doubts = []
    if lr == "one digit off":
        doubts.append(f"LR number differs by one digit (photo {p_lr}, system {s_lr})")
    elif lr == "not read":
        doubts.append("LR number not readable on photo")
    if amt == "not read":
        doubts.append("LR amount not readable on photo")
    elif amt == "doubtful reading":
        doubts.append(f"LR amount read as {_rs(r['Photo LR Amount'])} - looks like a misread, check photo")
    elif amt.startswith("system amount is on the LR"):
        doubts.append("system amount is on the LR, but not as the total")
    elif amt.startswith(("LR higher", "LR lower")):
        doubts.append(f"small amount difference {_rs(diff)} vs {ref_name} {_rs(ref)}")
    if "disagree" in (str(r.get("LR No confidence")), str(r.get("Amount confidence"))) and not doubts:
        doubts.append("photo hard to read - two readings differ")
    if act == "Review":
        return "; ".join(doubts) or "check photo"
    if amt == "freight matches, LR adds charges":
        return f"OK - LR freight matches; LR total adds charges of {_rs(diff)}"
    if amt.startswith("match (LR covers"):
        return f"OK - LR amount matches the total of the {n} manifests on this LR"
    if amt == "no system amount":
        return "OK - LR number matches (no freight / CN in system to compare)"
    return "OK - LR number and amount match"


def _system_lr(value: Any, check: str) -> Any:
    """The system often holds a transporter name or a package code instead of an LR number:
    say so, so the reviewer does not read 'Nikoshe Transport' as the LR number."""
    if check == "missing in system":
        return "not filled" if _blank(value) else f"not filled ({str(value).strip()})"
    return value


def lr_sheet(checks: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    pk = full.set_index("manifest_id")
    get = lambda mid, col: pk.at[mid, col] if (col in pk.columns and mid in pk.index) else None  # noqa: E731
    out = pd.DataFrame({
        "Action": checks["Action"],
        "Reason": checks.apply(reason, axis=1),
        "State": checks["state"],
        "FC": checks["fc"],
        "Package IDs": [get(m, "package_codes") for m in checks["manifest_id"]],
        "Manifest ID": checks["manifest_id"],
        "Transporter": checks["transport_name"],
        "Dispatch date": checks["dispatch_on"],
        "LR No (system)": [_system_lr(v, c) for v, c in zip(checks["System LR No"], checks["LR No check"])],
        "LR No (on photo)": checks["Photo LR No"],
        "LR Amount (on photo)": checks["Photo LR Amount"],
        "Freight (system)": checks["System Freight"],
        "CN (system)": checks["System CN"],
        "Difference (Rs)": checks["Difference (Rs)"],
        "Manifests on this LR": checks["Manifests on this LR"],
        "Boxes (on photo)": checks["Photo Boxes"],
        "Packages (system)": checks["System packages"],
        "LR photo": checks["lr_image_link"],
        **{c: checks[c] for c in REVIEW_COLUMNS},
    })
    order = {a: i for i, a in enumerate(ACTIONS)}
    return out.sort_values(["State", "FC", "Action"],
                           key=lambda s: s.map(order) if s.name == "Action" else s.fillna(""),
                           kind="stable").reset_index(drop=True)


def package_sheet(lrs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in lrs.iterrows():
        codes = [c.strip() for c in str(r["Package IDs"] or "").split(",") if c.strip() and c.strip() != "nan"]
        for code in codes or [None]:
            rows.append({"Package ID": code, "Manifest ID": r["Manifest ID"], "State": r["State"], "FC": r["FC"],
                         "LR No (system)": r["LR No (system)"], "LR No (on photo)": r["LR No (on photo)"],
                         "LR Amount (on photo)": r["LR Amount (on photo)"], "Action": r["Action"],
                         "Reason": r["Reason"], "LR photo": r["LR photo"]})
    return pd.DataFrame(rows)


def summary_sheet(lrs: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab([lrs["State"].fillna("-"), lrs["FC"].fillna("-")], lrs["Action"]) \
        .reindex(columns=ACTIONS, fill_value=0)
    t["LRs"] = t.sum(axis=1)
    t["To act on"] = t["LRs"] - t["OK"] - t["Review"]
    t["OK %"] = (t["OK"] / t["LRs"] * 100).round(1)
    t = t.reset_index()
    total = {"State": "All", "FC": "All", **{c: int(t[c].sum()) for c in ACTIONS + ["LRs", "To act on"]}}
    total["OK %"] = round(total["OK"] / total["LRs"] * 100, 1) if total["LRs"] else 0
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


HOW_TO = [
    ("Re-upload photo", "The photo is not an LR, is missing or cannot be read. Upload a clear photo of the LR."),
    ("Check LR number", "The LR number on the photo is different from the system. Correct the system or the photo."),
    ("Check amount", "The amount on the LR differs from the system freight / CN by more than Rs 50 and 10%."),
    ("Fill LR number", "The system has no LR number. Enter the number shown in 'LR No (on photo)'."),
    ("Review", "Small doubt (one digit, small amount difference, hard-to-read photo). Open the photo and confirm."),
    ("OK", "LR number and amount on the photo agree with the system."),
    ("Manifests on this LR", "One LR can cover several manifests; the amount is compared with their total."),
    ("Correct LR No / Correct Amount", "If the value 'on photo' is read wrongly, write the right value here. "
                                       "Reviewed files go to the feedback folder; they teach the model."),
    ("Reviewer Note", "Anything else, e.g. 'system amount wrong', 'LR belongs to another manifest'."),
]


def write(checks: pd.DataFrame, full: pd.DataFrame, folder: Path, stamp: str) -> Path:
    from openpyxl.styles import Alignment, Font, PatternFill

    lrs = lr_sheet(checks, full)
    path = Path(folder) / f"LR_check_{stamp}.xlsx"
    sheets = [("Summary", summary_sheet(lrs), "C2"), ("LR check", lrs, "C2"),
              ("Packages", package_sheet(lrs), "B2"),
              ("How to use", pd.DataFrame(HOW_TO, columns=["Column / Action", "Meaning"]), None)]
    widths = {"Reason": 60, "Package IDs": 30, "Transporter": 28, "LR photo": 18, "Meaning": 100,
              "Reviewer Note": 30}
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for name, frame, freeze in sheets:
            frame.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            ws.freeze_panes = freeze
            if ws.max_row > 1:
                ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                width = widths.get(cell.value) or min(max(len(str(cell.value)) + 2, 10), 24)
                ws.column_dimensions[cell.column_letter].width = width
            for cell in ws[1]:
                col = ws[cell.column_letter][1:]
                if cell.value == "LR photo":
                    for c in col:
                        if c.value:
                            c.hyperlink, c.value, c.style = c.value, "open photo", "Hyperlink"
                elif cell.value == "Action":
                    for c in col:
                        if c.value in FILLS:
                            c.fill = PatternFill("solid", fgColor=FILLS[c.value])
                elif cell.value in ("Reason", "Package IDs", "Meaning"):
                    for c in col:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
                elif cell.value in REVIEW_COLUMNS:
                    cell.fill = PatternFill("solid", fgColor="FFF2CC")
    return path
