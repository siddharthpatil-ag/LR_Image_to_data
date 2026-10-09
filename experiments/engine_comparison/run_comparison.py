"""Run several OCR / vision engines on the same labelled LR images and score them.

    python experiments/engine_comparison/run_comparison.py \
        --engines easyocr surya paddle qwen_vl --out experiments/engine_comparison/results

eval_set.csv = rows the ops team reviewed (Human Verdict + Correct Transporter Name),
joined back to the BigQuery export so the images can be downloaded. The transporter
memory is switched OFF here: it was learned from these very rows and would leak the
answers. Thresholds are the configured ones (same for every engine).

Metrics per engine
  name_read_ok       engine read the transporter printed on the LR (fuzzy >= 85 vs. the
                     reviewer's name; only rows where a name is known)
  verdict_exact      verdict == expected (MATCH / MISMATCH)
  verdict_acceptable exact, or any non-MATCH verdict where a non-match was expected
                     (everything non-MATCH goes to a human anyway)
  false_match        MATCH given although reviewers said Not Match   <- the costly error
  missed_match       reviewers said Match but the engine did not reach MATCH
  no_read            engine produced no transporter name at all
  sec_per_image      wall time per unique image, model already loaded
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from lr_verify.config import load_settings  # noqa: E402
from lr_verify.data.loader import load_from_file  # noqa: E402
from lr_verify.learn.memory import TransporterMemory  # noqa: E402
from lr_verify.match.fuzzy import NameMatcher  # noqa: E402
from lr_verify.pipeline import VerificationPipeline  # noqa: E402

log = logging.getLogger("compare")
NON_MATCH = {"MISMATCH", "REVIEW", "NOT_AN_LR", "NO_TEXT", "NON_MATCH"}


def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the tabulate dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) if not isinstance(c, tuple) else " ".join(str(x) for x in c if x != "") for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(rows)


def score(report: pd.DataFrame, eval_df: pd.DataFrame, engine: str, sec_per_image: float,
          load_sec: float) -> tuple[pd.DataFrame, dict]:
    m = NameMatcher()
    df = eval_df.merge(report.drop_duplicates("package_code"), on="package_code", how="left", suffixes=("", "_rep"))
    read = df["lr_transporter_name_latin"].fillna(df["lr_transporter_name"])
    truth = df["true_transporter_on_lr"]
    has_truth = truth.notna() & (truth.astype(str).str.strip() != "")
    df["name_read_ok"] = [
        bool(isinstance(r, str) and r.strip()) and m.score_pair(str(t), r).score >= 85 if ok else None
        for t, r, ok in zip(truth, read, has_truth)
    ]
    df["no_read"] = read.isna() | (read.astype(str).str.strip() == "")
    exp = df["expected_verdict"]
    df["verdict_exact"] = df["verdict"] == exp
    df["verdict_acceptable"] = df["verdict_exact"] | (exp.isin(NON_MATCH) & df["verdict"].isin(NON_MATCH))
    df["false_match"] = (df["verdict"] == "MATCH") & (exp != "MATCH")
    df["missed_match"] = (df["verdict"] != "MATCH") & (exp == "MATCH")
    df["engine"] = engine
    n = len(df)
    summary = {
        "engine": engine, "rows": n, "images": int(df["manifest_id"].nunique()),
        "name_read_ok": round(float(df.loc[has_truth, "name_read_ok"].mean()), 3),
        "name_rows": int(has_truth.sum()),
        "verdict_exact": round(float(df["verdict_exact"].mean()), 3),
        "verdict_acceptable": round(float(df["verdict_acceptable"].mean()), 3),
        "false_match": int(df["false_match"].sum()),
        "missed_match": int(df["missed_match"].sum()),
        "auto_matched": int((df["verdict"] == "MATCH").sum()),
        "no_read": int(df["no_read"].sum()),
        "errors": int(df["verdict"].eq("ERROR").sum()),
        "sec_per_image": round(sec_per_image, 2), "model_load_sec": round(load_sec, 1),
    }
    return df, summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["easyocr", "surya", "paddle", "qwen_vl"])
    ap.add_argument("--eval-set", default=str(HERE / "eval_set.csv"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--limit", type=int, help="first N rows only (smoke test)")
    ap.add_argument("--no-cache", action="store_true", help="ignore cached OCR results")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    os.environ.setdefault("LR_KEEP_IMAGES", "1")              # the same photos feed every engine
    settings = load_settings()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    eval_df = pd.read_csv(args.eval_set, encoding="utf-8-sig")
    df = load_from_file(args.eval_set)
    if args.limit:
        df = df.head(args.limit)
        eval_df = eval_df[eval_df["package_code"].isin(df["package_code"])]
    log.info("evaluation set: %d rows, %d images, expected=%s", len(df), df["lr_image_path"].nunique(),
             eval_df["expected_verdict"].value_counts().to_dict())

    # download once (kept); every engine then reads the same files
    first = VerificationPipeline(settings, engine=args.engines[0])
    t0 = time.time()
    df = first.downloader.download_batch(df)
    log.info("images ready in %.0fs (%d download errors)", time.time() - t0, df["download_error"].notna().sum())
    df = df.drop(columns=["image_path", "download_error"])

    summaries, scored = [], []
    for engine in args.engines:
        log.info("================ engine: %s ================", engine)
        pipe = VerificationPipeline(settings, engine=engine)
        pipe.memory = TransporterMemory(out / "_no_memory.json")     # empty: no leakage from labels
        pipe.keep_images = True
        try:
            t0 = time.time()
            pipe._engine(engine)                                       # load the model
            load_sec = time.time() - t0
            t0 = time.time()
            report = pipe.run(df, use_cache=not args.no_cache, write_report=False)
            elapsed = time.time() - t0
        except Exception as exc:  # noqa: BLE001
            log.exception("engine %s failed: %s", engine, exc)
            summaries.append({"engine": engine, "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        n_img = int(report["image_path"].nunique()) if "image_path" in report else len(report)
        rows, summary = score(report, eval_df, engine, elapsed / max(n_img, 1), load_sec)
        report.to_csv(out / f"report_{engine}.csv", index=False, encoding="utf-8-sig")
        rows.to_csv(out / f"scored_{engine}.csv", index=False, encoding="utf-8-sig")
        summaries.append(summary)
        scored.append(rows)
        log.info("%s", json.dumps(summary, ensure_ascii=False))

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out / "summary.csv", index=False)
    md = [f"# Engine comparison ({datetime.now():%Y-%m-%d})", "",
          f"{len(eval_df)} reviewed rows / {eval_df['manifest_id'].nunique()} LR images, "
          f"{eval_df['state'].nunique()} states. Transporter memory off, thresholds "
          f"{settings.get('matching.thresholds')}.", "", md_table(summary_df), ""]
    if scored:
        all_rows = pd.concat(scored)
        by_state = (all_rows.groupby(["state", "engine"])[["name_read_ok", "verdict_acceptable"]].mean()
                    .round(2).unstack("engine"))
        md += ["## By state", "", md_table(by_state, index=True), ""]
        wide = all_rows.pivot_table(index=["manifest_id", "state", "transport_name", "true_transporter_on_lr",
                                           "expected_verdict"],
                                    columns="engine", values="lr_transporter_name_latin", aggfunc="first")
        wide.to_csv(out / "names_side_by_side.csv", encoding="utf-8-sig")
        verd = all_rows.pivot_table(index="manifest_id", columns="engine", values="verdict", aggfunc="first")
        verd.to_csv(out / "verdicts_side_by_side.csv", encoding="utf-8-sig")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
