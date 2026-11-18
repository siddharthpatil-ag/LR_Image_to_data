"""v3 speed vs v2: the same photos, read by the v2 setup (cache/fields/) and by v3 (cache/fields_v3/).

    python scripts/compare_v3_speed.py [--model qwen3-vl-8b] [--out <folder>]

Compares, per photo read by both: LR number (digits), LR amount, boxes, transporter name, "is an LR",
and the seconds per photo. Writes v3_vs_v2_<stamp>.xlsx (Summary + one row per photo, differences
first) into --out (default paths.output_dir, which the v3 notebook points to output_v3/).
Nothing here touches the v2 cache or the daily output.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

import pandas as pd

from lr_verify.config import load_settings
from lr_verify.fields.parse import clean_reading, lr_digits


def _load(folder: Path) -> dict[str, dict]:
    out = {}
    for p in folder.glob("*.json"):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return out


def _name(v) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v or "").lower())


def _same_amount(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1)


def compare(v2_dir: Path, v3_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    v2, v3 = _load(v2_dir), _load(v3_dir)
    rows = []
    for stem in sorted(set(v2) & set(v3)):
        a, b = clean_reading(v2[stem].get("data")), clean_reading(v3[stem].get("data"))
        lr_a, lr_b = lr_digits(a["lr_number_raw"] or ""), lr_digits(b["lr_number_raw"] or "")
        row = {
            "photo": stem,
            "LR No v2": a["lr_number_raw"], "LR No v3": b["lr_number_raw"], "LR No same": lr_a == lr_b,
            "Amount v2": a["lr_amount"], "Amount v3": b["lr_amount"],
            "Amount same": _same_amount(a["lr_amount"], b["lr_amount"]),
            "Boxes v2": a["boxes"], "Boxes v3": b["boxes"], "Boxes same": a["boxes"] == b["boxes"],
            "Transporter v2": a.get("transporter_name"), "Transporter v3": b.get("transporter_name"),
            "Transporter same": _name(a.get("transporter_name")) == _name(b.get("transporter_name")),
            "Is LR v2": a["is_lorry_receipt"], "Is LR v3": b["is_lorry_receipt"],
            "Seconds v2": v2[stem].get("seconds"), "Seconds v3": v3[stem].get("seconds"),
            "Batch v3": v3[stem].get("batch"),
            "Answer chars v2": len(v2[stem].get("answer") or ""),
            "Answer chars v3": len(v3[stem].get("answer") or ""),
            "Error v3": v3[stem].get("error"),
        }
        row["All same"] = row["LR No same"] and row["Amount same"] and row["Boxes same"] and row["Transporter same"]
        rows.append(row)
    detail = pd.DataFrame(rows)
    if detail.empty:
        return pd.DataFrame([{"Photos read by both": 0}]), detail
    detail = detail.sort_values("All same", kind="stable").reset_index(drop=True)
    med = lambda c: round(statistics.median(detail[c].dropna()), 1) if detail[c].notna().any() else None  # noqa: E731
    pct = lambda c: round(detail[c].mean() * 100, 1)  # noqa: E731
    s2, s3 = med("Seconds v2"), med("Seconds v3")
    summary = pd.DataFrame([{
        "Photos read by both": len(detail),
        "LR No same %": pct("LR No same"), "Amount same %": pct("Amount same"),
        "Boxes same %": pct("Boxes same"), "Transporter same %": pct("Transporter same"),
        "All four same %": pct("All same"),
        "Median s/photo v2": s2, "Median s/photo v3": s3,
        "Speed-up": round(s2 / s3, 2) if s2 and s3 else None,
        "Hours for 911 photos v2": round(s2 * 911 / 3600, 1) if s2 else None,
        "Hours for 911 photos v3": round(s3 * 911 / 3600, 1) if s3 else None,
        "Median answer chars v2": med("Answer chars v2"), "Median answer chars v3": med("Answer chars v3"),
        "v3 errors": int(detail["Error v3"].notna().sum()),
    }]).T.reset_index()
    summary.columns = ["Measure", "Value"]
    return summary, detail


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3-vl-8b")
    ap.add_argument("--out", help="folder for the workbook (default: paths.output_dir)")
    args = ap.parse_args()
    settings = load_settings()
    cache = settings.path("paths.cache_dir")
    sub = settings.get("fields.cache_subdir", "fields_v3")
    summary, detail = compare(cache / "fields" / args.model, cache / sub / args.model)
    print(summary.to_string(index=False))
    out = Path(args.out) if args.out else settings.path("paths.output_dir")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"v3_vs_v2_{datetime.now():%Y%m%d_%H%M}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        summary.to_excel(xl, sheet_name="Summary", index=False)
        detail.to_excel(xl, sheet_name="Photos", index=False)
    print(f"comparison workbook: {path}")


if __name__ == "__main__":
    main()
