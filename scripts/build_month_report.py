"""Build the month mail report (states x days: Unique LR / Name mismatch / LR No mismatch).

    python scripts/build_month_report.py --folder <dir with LR_check_history.csv + LR_check_*.xlsx> --month 2026-11

With --rescore, the name / LR-number flags of every history row are worked out again from the
'LR check' sheet of the run that wrote it, with today's rules (older runs, before 2026-11-18,
counted an LR number entered as its last 4 / 2 digits as a mismatch).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lr_verify.fields.ground import LR_MISMATCH, NAME_MISMATCH, HISTORY_FILE  # noqa: E402
from lr_verify.fields.match import lr_check  # noqa: E402
from lr_verify.fields.monthly import write_month_report  # noqa: E402
from lr_verify.fields.parse import score_lr  # noqa: E402


def rescore(history: pd.DataFrame, folder: Path) -> pd.DataFrame:
    h = history.copy()
    for run in sorted(h["run"].unique()):
        wb = folder / f"LR_check_{run}.xlsx"
        if not wb.exists():
            print(f"  {wb.name} not found - keeping the flags of run {run} as saved")
            continue
        sheet = pd.read_excel(wb, sheet_name="LR check", dtype=str).drop_duplicates("Manifest ID")
        sheet = sheet.set_index(sheet["Manifest ID"].str.strip())
        idx = h.index[h["run"] == run]
        for i in idx:
            mid = str(h.at[i, "manifest_id"]).strip()
            if mid not in sheet.index:
                continue
            r = sheet.loc[mid]
            ok = str(r.get("Action")) != "Re-upload photo"
            sys_lr = str(r.get("LR No (system)") or "")
            if sys_lr.lower().startswith("not filled"):
                lr = "missing in system"
            else:
                photo = r.get("LR No (on photo)")
                lr = lr_check(score_lr(None if pd.isna(photo) else photo, sys_lr))
            h.at[i, "lr_mismatch"] = ok and lr in LR_MISMATCH
            if "Transporter check" in sheet.columns:
                h.at[i, "name_mismatch"] = ok and str(r.get("Transporter check")) in NAME_MISMATCH
    return h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, type=Path)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--last-day", type=int, default=None, help="last day of the month to show (default: month end)")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    hist = pd.read_csv(a.folder / HISTORY_FILE, dtype=str, keep_default_na=False)
    for c in ("name_mismatch", "lr_mismatch"):
        hist[c] = hist[c].str.lower() == "true"
    if a.rescore:
        before = hist[["name_mismatch", "lr_mismatch"]].sum()
        hist = rescore(hist, a.folder)
        after = hist[["name_mismatch", "lr_mismatch"]].sum()
        print(f"rescored: name {before['name_mismatch']} -> {after['name_mismatch']}, "
              f"LR no {before['lr_mismatch']} -> {after['lr_mismatch']} (all months)")
    out = a.out or a.folder / f"LR_month_report_{a.month}.xlsx"
    print(write_month_report(hist, a.month, out, a.last_day))


if __name__ == "__main__":
    main()
