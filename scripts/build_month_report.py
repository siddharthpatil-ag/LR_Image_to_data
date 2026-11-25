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


def fill_upload_dates(history: pd.DataFrame, csv_dir: Path) -> pd.DataFrame:
    """Fill upload_date (lr_update_date) of history rows from the run CSVs (latest date per manifest)."""
    frames = [pd.read_csv(f, dtype=str, usecols=lambda c: c in ("manifest_id", "lr_update_date"))
              for f in sorted(Path(csv_dir).glob("*.csv"))]
    frames = [f for f in frames if "lr_update_date" in f.columns]
    if not frames:
        return history
    up = pd.concat(frames).dropna().groupby("manifest_id")["lr_update_date"].max().str[:10]
    h = history.copy()
    if "upload_date" not in h.columns:
        h["upload_date"] = ""
    blank = h["upload_date"].fillna("").str.len() < 10
    h.loc[blank, "upload_date"] = h.loc[blank, "manifest_id"].map(up).fillna("")
    print(f"upload date filled for {int((h['upload_date'].str.len() >= 10).sum())} of {len(h)} history rows")
    return h


def apply_labels(history: pd.DataFrame, sources: list[Path]) -> pd.DataFrame:
    """Name / LR no flags after the ground team's verdicts (fields.review.apply_to_flags)."""
    from lr_verify.fields import review
    frames = []
    for p in sources:                                          # later sources win per manifest
        if p.suffix.lower() == ".csv":
            frames.append(pd.read_csv(p, dtype=object, keep_default_na=False).replace("", None))
        else:
            frames.append(review.parse_review(p))
    labels = pd.concat(frames, ignore_index=True)
    labels["manifest_id"] = pd.to_numeric(labels["manifest_id"]).astype(int)
    labels = labels.drop_duplicates("manifest_id", keep="last")
    before = history[["name_mismatch", "lr_mismatch"]].sum()
    out = review.apply_to_flags(history, review.ReviewKnowledge(labels))
    after = out[["name_mismatch", "lr_mismatch"]].sum()
    print(f"after reviews: name {before['name_mismatch']} -> {after['name_mismatch']}, "
          f"LR no {before['lr_mismatch']} -> {after['lr_mismatch']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True, type=Path)
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--last-day", type=int, default=None, help="last day of the month to show (default: month end)")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--csv-dir", type=Path, default=None, help="run CSVs, to fill missing upload dates")
    ap.add_argument("--labels", type=Path, nargs="*", default=None,
                    help="v2_labels.csv and/or reviewed LR_check xlsx: counts follow the reviewers' verdicts")
    ap.add_argument("--save-history", type=Path, default=None, help="write the completed history here")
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
    if a.csv_dir:
        hist = fill_upload_dates(hist, a.csv_dir)
    if a.save_history:
        hist.to_csv(a.save_history, index=False, encoding="utf-8")
    if a.labels:
        hist = apply_labels(hist, a.labels)
    out = a.out or a.folder / f"LR_month_report_{a.month}.xlsx"
    print(write_month_report(hist, a.month, out, a.last_day))


if __name__ == "__main__":
    main()
