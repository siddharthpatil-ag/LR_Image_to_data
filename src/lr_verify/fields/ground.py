"""The ground-team workbook: only what a reviewer needs, one plain reason per LR.

    LR_check_<date>.xlsx
      Adherence  - state-wise score: amount 40 + LR no 30 + transporter 30 = 100
      Summary    - per state, plain counts: unique packages, unique LR, name / LR no / amount mismatch
      LR check   - one row per LR (manifest): packages, LR no and amount on the photo vs system,
                   Action + Reason, photo link, columns for the reviewer's correction
      Packages   - one row per package -> its manifest, LR and Action (look up any package)
      How to use - what each Action means

Every run also adds its LRs to LR_check_history.csv and rebuilds LR_check_master.xlsx
(day-wise and month-wise counts per state + trend sheets) in the same folder.

The full model detail stays in lr_v2_fields_<stamp>.xlsx (for tuning, not for the field).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .match import ACTIONS, REVIEW_COLUMNS

FILLS = {"Re-upload photo": "F4B6B6", "Check LR number": "F8CBAD", "Check amount": "FFE699",
         "Check transporter": "D9C3E9", "Fill LR number": "BDD7EE", "Review": "E2EFDA"}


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
    if act == "Check transporter":
        if r.get("Transporter check") == "no system name":
            return f"No transporter in system - photo shows {r.get('Photo Transporter')}"
        return f"Transporter on photo '{r.get('Photo Transporter')}' is not system '{r.get('transport_name')}'"
    if act == "Fill LR number":
        return f"No LR number in system - photo shows {p_lr}"
    doubts = []
    if r.get("Transporter check") == "close":
        doubts.append(f"transporter name on photo '{r.get('Photo Transporter')}' only partly matches system")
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
    if r.get("Accepted by reviewer") is True:
        return "OK - a reviewer marked this flag 'Flag not needed' earlier"
    if "reviewer" in (str(r.get("LR No confidence")), str(r.get("Amount confidence"))):
        return "OK - with the value a reviewer corrected earlier"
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
        "Transporter (system)": checks["transport_name"],
        "Transporter (on photo)": checks["Photo Transporter"],
        "Transporter check": checks["Transporter check"],
        "Dispatch date": checks["dispatch_on"],
        "LR No (system)": [_system_lr(v, c) for v, c in zip(checks["System LR No"], checks["LR No check"])],
        "LR No (on photo)": checks["Photo LR No"],
        "LR Amount (on photo)": checks["Photo LR Amount"],
        "Freight (system)": checks["System Freight"],
        "CN (system)": checks["System CN"],
        "Difference (Rs)": checks["Difference (Rs)"],
        "Manifests on this LR": checks["Manifests on this LR"],
        "Adherence %": checks["Adherence %"],
        "Amount pts (40)": checks["Amount points"],
        "LR No pts (30)": checks["LR No points"],
        "Transporter pts (30)": checks["Transporter points"],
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
                         "LR Amount (on photo)": r["LR Amount (on photo)"],
                         "Transporter (system)": r["Transporter (system)"],
                         "Transporter (on photo)": r["Transporter (on photo)"], "Action": r["Action"],
                         "Reason": r["Reason"], "LR photo": r["LR photo"]})
    return pd.DataFrame(rows)


SUMMARY_COLUMNS = ["Unique packages", "Unique LR", "Name mismatch", "LR number mismatch", "Amount mismatch"]
NAME_MISMATCH = ("different", "no system name")                # 'close' / 'not read' = not counted
LR_MISMATCH = ("different", "missing in system")              # 'one digit off' / 'not read' = not counted
HISTORY_FILE = "LR_check_history.csv"                          # one row per manifest, every run
MASTER_FILE = "LR_check_master.xlsx"                           # day-wise / month-wise per state


def _codes(v: Any) -> list[str]:
    return [] if _blank(v) else [c.strip() for c in str(v).split(",") if c.strip() and c.strip() != "nan"]


def lr_flags(checks: pd.DataFrame, full: pd.DataFrame, run_date: str | None = None) -> pd.DataFrame:
    """One row per manifest with the three mismatch flags. Bad photos (not an LR / missing /
    unreadable) are never a mismatch: nothing could be compared. Feeds the Summary and the master."""
    pk = full.drop_duplicates("manifest_id").set_index("manifest_id")
    get = lambda mid, col: pk.at[mid, col] if (col in pk.columns and mid in pk.index) else None  # noqa: E731
    ok = checks["Photo check"] == "ok"
    amt_pts = pd.to_numeric(checks["Amount points"], errors="coerce")
    day = pd.to_datetime(checks["dispatch_on"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
    if run_date:
        day = day.fillna(pd.Timestamp(run_date))
    packages = []
    for mid in checks["manifest_id"]:
        codes = _codes(get(mid, "package_codes"))
        if not codes:                                          # no codes in the CSV: one placeholder per box
            n = pd.to_numeric(get(mid, "package_count"), errors="coerce")
            codes = [f"{mid}#{i}" for i in range(int(n) if pd.notna(n) and n > 0 else 1)]
        packages.append(",".join(codes))
    return pd.DataFrame({
        "Date": day.dt.strftime("%Y-%m-%d"),
        "State": checks["state"].fillna("-").astype(str).values,
        "manifest_id": checks["manifest_id"].astype(str).values,
        "lr_group": (checks["lr_group"] if "lr_group" in checks.columns else checks["manifest_id"]).astype(str).values,
        "packages": packages,
        "name_mismatch": (ok & checks["Transporter check"].isin(NAME_MISMATCH)).values,
        "lr_mismatch": (ok & checks["LR No check"].isin(LR_MISMATCH)).values,
        "amount_mismatch": (ok & (amt_pts == 0)).values,
    })


def count_by(flags: pd.DataFrame, keys: list[str], total: bool = True) -> pd.DataFrame:
    """Absolute counts per key. An LR that covers several manifests is counted once, and is a
    mismatch when any of its manifests is."""
    def block(g: pd.DataFrame) -> dict:
        lr = g.groupby("lr_group")[["name_mismatch", "lr_mismatch", "amount_mismatch"]].any()
        pkgs = {c for v in g["packages"] for c in _codes(v)}
        return {"Unique packages": len(pkgs), "Unique LR": len(lr),
                "Name mismatch": int(lr["name_mismatch"].sum()), "LR number mismatch": int(lr["lr_mismatch"].sum()),
                "Amount mismatch": int(lr["amount_mismatch"].sum())}

    if flags.empty:
        return pd.DataFrame(columns=keys + SUMMARY_COLUMNS)
    rows = [{**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **block(g)}
            for k, g in flags.groupby(keys, sort=True)]
    if total:
        rows.append({**{k: "All" for k in keys}, **block(flags)})
    return pd.DataFrame(rows, columns=keys + SUMMARY_COLUMNS)


def summary_sheet(flags: pd.DataFrame) -> pd.DataFrame:
    return count_by(flags, ["State"])


def update_master(flags: pd.DataFrame, folder: Path, stamp: str) -> Path:
    """Append this run to the history (a manifest seen again replaces its older row, so re-runs
    and overlapping CSVs never double count) and rebuild the master workbook from it."""
    from openpyxl.styles import Alignment, Font

    folder = Path(folder)
    hist_path = folder / HISTORY_FILE
    new = flags.assign(run=stamp)
    if hist_path.exists():
        old = pd.read_csv(hist_path, dtype=str, keep_default_na=False)
        for c in ("name_mismatch", "lr_mismatch", "amount_mismatch"):
            old[c] = old[c].str.lower() == "true"
        new = pd.concat([old[~old["manifest_id"].isin(set(new["manifest_id"]))], new], ignore_index=True)
    new = new.sort_values(["Date", "State", "manifest_id"], kind="stable").reset_index(drop=True)
    new.to_csv(hist_path, index=False, encoding="utf-8")

    daily = count_by(new, ["Date", "State"], total=False)
    day_all = count_by(new, ["Date"], total=False).assign(State="All")
    daily = pd.concat([daily, day_all], ignore_index=True)
    daily["_all"] = daily["State"] == "All"
    daily = daily.sort_values(["Date", "_all", "State"], kind="stable").drop(columns="_all")
    monthly = count_by(new.assign(Month=new["Date"].str[:7]), ["Month", "State"])
    trend = {}
    for col in ("Name mismatch", "LR number mismatch", "Amount mismatch", "Unique LR"):
        t = daily.pivot(index="State", columns="Date", values=col).fillna(0).astype(int)
        trend[col] = t.reindex([s for s in t.index if s != "All"] + ["All"]).reset_index()

    path = folder / MASTER_FILE
    sheets = [("Day-wise", daily, "C2"), ("Month-wise", monthly, "C2")] + \
             [(f"Trend - {k}"[:31], v, "B2") for k, v in trend.items()]
    try:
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
                    ws.column_dimensions[cell.column_letter].width = min(max(len(str(cell.value)) + 2, 11), 24)
    except PermissionError:                                    # open in Excel: history is saved, rebuild next run
        import logging
        logging.getLogger(__name__).warning("%s is open - close it; it is rebuilt on the next run", path)
    return path


def _met(points: pd.Series, weight: float) -> pd.Series:
    p = pd.to_numeric(points, errors="coerce")
    return (p >= weight).where(p.notna())                      # NaN = part not checked


def adherence_sheet(lrs: pd.DataFrame) -> pd.DataFrame:
    """State-wise (then FC) adherence: amount 40 + LR no 30 + transporter 30."""
    d = lrs.assign(_score=pd.to_numeric(lrs["Adherence %"], errors="coerce"),
                   _amt=_met(lrs["Amount pts (40)"], 40), _lr=_met(lrs["LR No pts (30)"], 30),
                   _name=_met(lrs["Transporter pts (30)"], 30),
                   State=lrs["State"].fillna("-"), FC=lrs["FC"].fillna("-"))

    def block(g: pd.DataFrame) -> dict:
        pct = lambda s: round(s.dropna().astype(float).mean() * 100, 1) if s.notna().any() else None  # noqa: E731
        scored = g["_score"].dropna()
        return {"LRs": len(g), "LRs scored": len(scored),
                "Avg adherence %": round(scored.mean(), 1) if len(scored) else None,
                "LRs 100% correct": int((scored >= 100).sum()),
                "100% correct share": round((scored >= 100).mean() * 100, 1) if len(scored) else None,
                "Amount met % (40)": pct(g["_amt"]), "LR No met % (30)": pct(g["_lr"]),
                "Transporter met % (30)": pct(g["_name"]),
                "Bad photo": int((g["Action"] == "Re-upload photo").sum())}

    rows = []
    for state, gs in d.groupby("State", sort=True):
        rows.append({"State": state, "FC": "All", **block(gs)})
        for fc, gf in gs.groupby("FC", sort=True):
            rows.append({"State": state, "FC": fc, **block(gf)})
    rows.append({"State": "All", "FC": "All", **block(d)})
    return pd.DataFrame(rows)


HOW_TO = [
    ("Verdict (dropdown)", "Pick one for every LR you checked. 'System wrong - fixed' = the flag was right and "
                           "the system entry is corrected. 'Photo read wrong' = the model misread the photo: "
                           "write the right value in Correct LR No / Correct Amount / Correct Transporter. "
                           "'Flag not needed' = photo and system are both fine (e.g. same company under another "
                           "name). Save the file as .xlsx in the Drive feedback folder (or leave it in output): "
                           "the next run learns from it."),
    ("Re-upload photo", "The photo is not an LR, is missing or cannot be read. Upload a clear photo of the LR."),
    ("Check LR number", "The LR number on the photo is different from the system. Correct the system or the photo."),
    ("Check amount", "The amount on the LR differs from the system freight / CN by more than Rs 50 and 10%."),
    ("Check transporter", "The transporter name on the LR is not the transporter in the system. "
                          "Correct the system (or write the right name in 'Correct Transporter')."),
    ("Fill LR number", "The system has no LR number. Enter the number shown in 'LR No (on photo)'."),
    ("Review", "Small doubt (one digit, small amount difference, hard-to-read photo). Open the photo and confirm."),
    ("OK", "LR number and amount on the photo agree with the system."),
    ("Manifests on this LR", "One LR can cover several manifests; the amount is compared with their total."),
    ("Correct LR No / Correct Amount", "If the value 'on photo' is read wrongly, write the right value here. "
                                       "Reviewed files go to the feedback folder; they teach the model."),
    ("Adherence %", "How much of the LR is entered correctly in the system: amount 40 + LR number 30 + "
                    "transporter 30 = 100. One digit off / name partly matching = half points. A part the "
                    "model could not read is left out and the score is scaled to 100 over the rest. "
                    "Bad photo (not an LR / missing / unreadable) = 0."),
    ("Adherence sheet", "Per state and FC: average adherence %, LRs fully correct (100%), and how often each "
                        "part was met (only LRs where that part could be checked)."),
    ("Summary sheet", "Per state, plain counts (no %): unique packages, unique LRs (an LR covering several "
                      "manifests counts once), and LRs with a transporter name mismatch (different / not in "
                      "system), LR number mismatch (different / not filled in system) or amount mismatch "
                      "(differs by more than Rs 50 and 10%, or no amount in system). Bad photos are not "
                      "counted as mismatches. Day-wise history: LR_check_master.xlsx in the same folder."),
    ("Reviewer Note","Anything else, e.g. 'system amount wrong', 'LR belongs to another manifest'."),
]


def write(checks: pd.DataFrame, full: pd.DataFrame, folder: Path, stamp: str) -> Path:
    from openpyxl.styles import Alignment, Font, PatternFill

    lrs = lr_sheet(checks, full)
    path = Path(folder) / f"LR_check_{stamp}.xlsx"
    sheets = [("Adherence", adherence_sheet(lrs), "C2"), ("Summary", summary_sheet(lr_flags(checks, full)), "B2"),
              ("LR check", lrs, "C2"),
              ("Packages", package_sheet(lrs), "B2"),
              ("How to use", pd.DataFrame(HOW_TO, columns=["Column / Action", "Meaning"]), None)]
    widths = {"Verdict": 22, "Reason": 60, "Package IDs": 30, "Transporter (system)": 28, "Transporter (on photo)": 28, "LR photo": 18, "Meaning": 100,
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
                if cell.value == "Verdict" and name == "LR check":
                    from openpyxl.worksheet.datavalidation import DataValidation

                    from .review import VERDICTS
                    dv = DataValidation(type="list", formula1='"' + ",".join(VERDICTS) + '"', allow_blank=True,
                                        showErrorMessage=True, errorTitle="Verdict",
                                        error="Pick a verdict from the list")
                    ws.add_data_validation(dv)
                    dv.add(f"{cell.column_letter}2:{cell.column_letter}{max(ws.max_row, 2)}")
    return path
