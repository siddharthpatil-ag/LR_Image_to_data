"""Month report for the mail: states down the side, one block of three columns per day.

    State | 1 Nov 2026                          | 2 Nov 2026 | ... | Month total
          | Unique LR | Name mismatch | LR No mismatch | ...

Day = upload date: the day the LR was entered / last updated in the system (lr_update_date),
whatever the dispatch date; rows saved before 2026-11-24 without it fall back to the dispatch date. Built from LR_check_history.csv (one row per manifest, the
latest run wins), so re-runs and overlapping CSVs never double count. An LR that covers several
manifests is counted once and is a mismatch when any of its manifests is. The LR amount is not part
of this report. Days with no run (holiday / code not run) show 0.
"""
from __future__ import annotations

import calendar
from pathlib import Path

import pandas as pd

METRICS = ["Unique LR uploaded", "Name mismatch", "LR No mismatch"]
FLAGS = {"Name mismatch": "name_mismatch", "LR No mismatch": "lr_mismatch"}


def with_day(history: pd.DataFrame) -> pd.DataFrame:
    """Add 'Day' = upload date, or the dispatch date when the upload date is missing."""
    h = history.copy()
    up = h["upload_date"].fillna("").astype(str) if "upload_date" in h.columns else pd.Series("", index=h.index)
    h["Day"] = up.where(up.str.len() >= 10, h["Date"].astype(str)).str[:10]
    return h


def last_day_with_data(history: pd.DataFrame, month: str) -> int | None:
    """Last upload day of the month seen so far: the report stops there instead of showing
    future days as 0. None (= whole month) when the month has no data."""
    days = with_day(history)["Day"]
    days = days[days.str[:7] == month]
    return int(days.max()[8:10]) if len(days) else None


def _bool(s: pd.Series) -> pd.Series:
    return s if s.dtype == bool else s.astype(str).str.lower().eq("true")


def month_counts(history: pd.DataFrame, month: str) -> pd.DataFrame:
    """Long table Date x State with the three counts for one month ('2026-11')."""
    h = with_day(history)
    h = h[h["Day"].str[:7] == month].copy()
    for c in FLAGS.values():
        h[c] = _bool(h[c])
    if h.empty:
        return pd.DataFrame(columns=["Date", "State"] + METRICS)
    lr = h.groupby(["Day", "State", "lr_group"])[list(FLAGS.values())].any().reset_index()
    out = lr.groupby(["Day", "State"]).agg(**{
        "Unique LR uploaded": ("lr_group", "size"),
        "Name mismatch": ("name_mismatch", "sum"),
        "LR No mismatch": ("lr_mismatch", "sum")}).reset_index().rename(columns={"Day": "Date"})
    return out


def write_month_report(history: pd.DataFrame, month: str, path: Path, last_day: int | None = None) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    year, mon = (int(x) for x in month.split("-"))
    n_days = last_day or calendar.monthrange(year, mon)[1]
    days = [f"{month}-{d:02d}" for d in range(1, n_days + 1)]
    counts = month_counts(history, month)
    dated = with_day(history)
    month_hist = dated[dated["Day"].str[:7] == month]
    states = sorted(s for s in month_hist["State"].dropna().astype(str).unique() if s not in ("", "-")) \
        + (["-"] if (month_hist["State"].astype(str) == "-").any() else [])
    cell = {(r.Date, r.State, m): int(getattr(r, m.replace(" ", "_"))) for r in
            counts.rename(columns=lambda c: c.replace(" ", "_")).itertuples() for m in METRICS} \
        if not counts.empty else {}

    wb = Workbook()
    ws = wb.active
    ws.title = calendar.month_abbr[mon] + f"-{str(year)[2:]}"
    thin = Side(style="thin", color="A6A6A6")
    box = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="1F4E78")
    sub_fill = PatternFill("solid", fgColor="DDEBF7")
    tot_fill = PatternFill("solid", fgColor="FFF2CC")
    zero_day_fill = PatternFill("solid", fgColor="F2F2F2")
    white_bold = Font(bold=True, color="FFFFFF")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.cell(1, 1, f"LR photo check - {calendar.month_name[mon]} {year} - state-wise, day-wise (by LR upload date)")
    ws.cell(1, 1).font = Font(bold=True, size=13)
    ws.cell(2, 1, "Day = date the LR was uploaded / entered in the system, whatever the dispatch date. Name mismatch = transporter on the LR photo is not the one entered in the system (or none "
                  "entered). LR No mismatch = LR number on the photo is not the one entered (or not filled). "
                  "Bad photos are not counted as mismatches. LR amount not included. 0 = no run that day / holiday.")
    ws.cell(2, 1).font = Font(italic=True, color="595959")
    top, sub, first = 4, 5, 6
    ws.cell(top, 1, "State").font = white_bold
    ws.merge_cells(start_row=top, start_column=1, end_row=sub, end_column=1)

    blocks = [(d, pd.Timestamp(d).strftime("%d %b %Y (%a)")) for d in days] + [("TOTAL", "Month total")]
    for i, (key, label) in enumerate(blocks):
        c0 = 2 + 3 * i
        ws.cell(top, c0, label)
        ws.merge_cells(start_row=top, start_column=c0, end_row=top, end_column=c0 + 2)
        for j, m in enumerate(METRICS):
            ws.cell(sub, c0 + j, m)
    rows = states + ["All states"]
    for r_i, st in enumerate(rows):
        r = first + r_i
        ws.cell(r, 1, st)
        for i, (key, _) in enumerate(blocks):
            c0 = 2 + 3 * i
            for j, m in enumerate(METRICS):
                if key == "TOTAL":
                    val = sum(cell.get((d, s, m), 0) for d in days for s in (states if st == "All states" else [st]))
                else:
                    val = sum(cell.get((key, s, m), 0) for s in (states if st == "All states" else [st]))
                ws.cell(r, c0 + j, val)

    last_col = 1 + 3 * len(blocks)
    day_has_data = {d: any(cell.get((d, s, METRICS[0]), 0) for s in states) for d in days}
    for r in range(top, first + len(rows)):
        for c in range(1, last_col + 1):
            x = ws.cell(r, c)
            x.border = box
            x.alignment = center if r < first or c > 1 else Alignment(vertical="center")
            block = (c - 2) // 3 if c > 1 else None
            if r == top:
                x.fill, x.font = head_fill, white_bold
            elif r == sub:
                x.fill, x.font = sub_fill, Font(bold=True)
            elif r == first + len(rows) - 1 or (block is not None and block == len(days)):
                x.fill, x.font = tot_fill, Font(bold=True)
            elif block is not None and not day_has_data[days[block]]:
                x.fill = zero_day_fill
            if r >= first and c > 1 and (c - 2) % 3 > 0 and isinstance(x.value, int) and x.value > 0:
                x.font = Font(bold=x.font.bold, color="C00000")
    ws.cell(top, 1).fill = head_fill
    ws.column_dimensions["A"].width = 12
    for c in range(2, last_col + 1):
        ws.column_dimensions[get_column_letter(c)].width = 10
    ws.row_dimensions[sub].height = 32
    ws.freeze_panes = ws.cell(first, 2)
    ws.sheet_view.zoomScale = 90

    # plain long table for filters / pivots
    lt = wb.create_sheet("Data (long)")
    grid = pd.MultiIndex.from_product([days, states], names=["Upload date", "State"]).to_frame(index=False)
    long = grid.merge(counts.rename(columns={"Date": "Upload date"}), on=["Upload date", "State"], how="left").fillna(0)
    for m in METRICS:
        long[m] = long[m].astype(int)
    lt.append(["Upload date", "State"] + METRICS)
    for row in long.itertuples(index=False):
        lt.append(list(row))
    for cl in lt[1]:
        cl.font = Font(bold=True)
    lt.freeze_panes = "A2"
    lt.auto_filter.ref = lt.dimensions

    path = Path(path)
    wb.save(path)
    return path
