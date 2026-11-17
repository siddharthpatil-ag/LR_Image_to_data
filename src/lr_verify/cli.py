"""Command line interface.

    lr-verify fetch   --lookback-days 3                 # BigQuery -> data/raw/*.csv
    lr-verify run     --input data/raw/x.csv [--engine easyocr|claude|cascade] [--limit N]
    lr-verify run     --from-bq --lookback-days 3
    lr-verify run     --input data/raw/today.csv --daily-sample   # stratified sample, cap 500
    lr-verify learn                                               # every new workbook in data/feedback
    lr-verify learn   data/feedback/reviewed.xlsx                  # one specific workbook
    lr-verify clean                                               # delete LR photos that are already OCR'd
    lr-verify ocr     path/to/image.jpg [--state MH] [--engine ...]
    lr-verify match   --system "OM TRANSPORT JBL-101756" --ocr "ॐ ट्रांसपोर्ट"
    lr-verify fields  --models qwen3-vl-8b,qwen3-vl-4b,qwen2.5-vl-3b --sample 150   # v2 bake-off
    lr-verify fields  --models qwen3-vl-8b                                         # v2 extraction
    lr-verify models  --local-dir /content/hf_models     # v2 weights: Drive copy (built once) -> local disk
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from .config import load_settings


def _setup_logging(settings, verbose: bool) -> None:
    for stream in (sys.stdout, sys.stderr):           # Windows consoles default to cp1252
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    log_dir = settings.path("paths.logs_dir")
    log_file = log_dir / f"lr_verify_{datetime.now():%Y%m%d}.log"
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def cmd_fetch(args, settings) -> int:
    from .data.loader import load_from_bigquery

    df = load_from_bigquery(settings, args.lookback_days, save_raw=True)
    print(f"{len(df)} rows fetched; saved under {settings.path('paths.raw_dir')}")
    return 0


def cmd_run(args, settings) -> int:
    from .data.loader import load_from_bigquery, load_from_file
    from .pipeline import VerificationPipeline

    source_file: Path | None = None
    if args.from_bq:
        df = load_from_bigquery(settings, args.lookback_days, save_raw=True)
    elif args.input:
        source_file = Path(args.input)
        df = load_from_file(args.input)
    else:
        # default: the newest CSV dropped into data/raw/incoming (or data/raw)
        raw = settings.path("paths.raw_dir")
        candidates = sorted(list((raw / "incoming").glob("*.csv")) + list(raw.glob("*.csv")),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            print(f"error: no CSV found in {raw / 'incoming'} - export sql/lr_transporter_merged_console.sql "
                  "from the BigQuery console and drop the file there (or pass --input)", file=sys.stderr)
            return 2
        print(f"using newest CSV: {candidates[0]}")
        source_file = candidates[0]
        df = load_from_file(candidates[0])
    if args.only_mode:
        df = df[df["mode"].isin(args.only_mode)] if "mode" in df.columns else df
    pipe = VerificationPipeline(settings, engine=args.engine)
    sample = args.sample if args.sample is not None else (
        int(settings.get("sampling.default_size", 150)) if args.daily_sample else None)
    from .ingest.downloader import ImageServerDown
    try:
        report = pipe.run(df, limit=args.limit, use_cache=not args.no_cache, sample=sample,
                          all_rows=args.all_rows)
    except ImageServerDown as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 3
    print(report["remarks"].value_counts().to_string())
    if args.archive and source_file is not None and source_file.parent.name == "incoming":
        import shutil
        processed = source_file.parent.parent / "processed"
        processed.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_file), str(processed / source_file.name))
        print(f"moved {source_file.name} -> {processed}")
    return 0


def cmd_learn(args, settings) -> int:
    from .learn.trainer import Trainer

    from .fields import review

    trainer = Trainer(settings)
    total = 0
    v2_books = [Path(wb) for wb in (args.workbook or []) if review.is_v2_review(Path(wb))]
    if not args.workbook or v2_books:                          # v2 ground-team reviews (LR_check_*.xlsx)
        _, v2 = review.learn(settings, [p.parent for p in v2_books] or None)
        print("v2 reviews:", json.dumps(v2, ensure_ascii=False))
        args.workbook = [wb for wb in (args.workbook or []) if Path(wb) not in v2_books] or None
        if v2_books and not args.workbook:
            return 0
    if args.workbook:
        summaries = [trainer.learn(Path(wb), Path(args.source) if args.source else None, max_batch=args.max_batch)
                     for wb in args.workbook]
    else:
        pending = trainer.pending_workbooks()
        if not pending:
            print(f"nothing new in {trainer.feedback_dir}")
            return 0
        print(f"{len(pending)} new workbook(s) in {trainer.feedback_dir}")
        summaries = trainer.learn_all(max_batch=args.max_batch)
    for summary in summaries:
        total += summary["rows_learned"]
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nlearned from {total} reviewed rows; memory now: {trainer.memory.stats()}")
    return 0


def cmd_clean(args, settings) -> int:
    """Free disk: LR photos whose OCR result is cached are re-downloadable, so drop them."""
    from .maintenance import clean_images, clean_outputs

    freed = clean_images(settings, all_images=args.all, dry_run=args.dry_run)
    print(f"images: {freed['deleted']} deleted, {freed['kept']} kept, {freed['mb']:.1f} MB freed"
          + (" (dry run)" if args.dry_run else ""))
    if args.outputs_older_than is not None:
        out = clean_outputs(settings, days=args.outputs_older_than, dry_run=args.dry_run)
        print(f"outputs older than {args.outputs_older_than} days: {out['deleted']} files, {out['mb']:.1f} MB")
    return 0


def cmd_ocr(args, settings) -> int:
    from .pipeline import VerificationPipeline

    pipe = VerificationPipeline(settings, engine=args.engine)
    hints = {"state": args.state, "system_name": args.system}
    ext, res = pipe.verify_image(Path(args.image), args.system or "", hints, use_cache=not args.no_cache)
    out = {"extraction": {k: v for k, v in ext.to_dict().items() if k != "lines"},
           "lines": [ln.text for ln in ext.lines], "match": res.to_dict() if args.system else None}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_match(args, settings) -> int:
    from .match.fuzzy import NameMatcher

    m = NameMatcher(settings.get("matching.weights"), settings.get("matching.thresholds"))
    res = m.match(args.system, args.ocr, [args.ocr])
    print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_fields(args, settings) -> int:
    """v2: read LR number, date, boxes and amounts from the photos (one or several models)."""
    from .fields.runner import FieldsRun, load_v2_csv
    from .ingest.downloader import ImageServerDown

    if args.input:
        source = Path(args.input)
    else:
        incoming = settings.path("paths.raw_dir") / "incoming_v2"
        candidates = sorted(incoming.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            print(f"error: no CSV in {incoming} - export sql/lr_v2_amounts_console.sql from the BigQuery "
                  "console and drop the file there (or pass --input)", file=sys.stderr)
            return 2
        source = candidates[0]
        print(f"using newest CSV: {source}")
    models = [m.strip() for m in (args.models or settings.get("fields.default_models", "")).split(",") if m.strip()]
    df = load_v2_csv(source)
    if args.limit:
        df = df.head(args.limit)
    try:
        if args.cross_check_all is not None:
            settings.raw.setdefault("fields", {})["cross_check_all"] = args.cross_check_all
        if getattr(args, "batch_size", None):
            settings.raw.setdefault("fields", {})["batch_size"] = args.batch_size
        path = FieldsRun(settings, models, fallback=not args.no_fallback).run(
            df, sample=args.sample, use_cache=not args.no_cache, seed=args.seed)
    except ImageServerDown as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 3
    print(f"report: {path}")
    return 0


def cmd_models(args, settings) -> int:
    """v2: model weights into Drive (paths.models_dir) once, then onto the local disk for reading."""
    from .fields.store import ensure_local, preset, stored_name

    keys = [m.strip() for m in (args.models or settings.get("fields.default_models", "")).split(",") if m.strip()]
    fallback = settings.get("fields.fallback_model")
    if len(keys) == 1 and fallback and fallback not in keys:
        keys.append(fallback)                                  # same rule as `fields`: one main model + fallback
    for key in keys:
        if args.local_dir:
            path = ensure_local(settings, key, Path(args.local_dir))
        else:
            import tempfile

            from .fields.store import build_store
            path = build_store(settings, key, Path(tempfile.gettempdir()))   # download scratch, not Drive
        print(f"{key}: {path}")
    print("Drive models folder:", settings.path("paths.models_dir"))
    for key in keys:
        store = settings.path("paths.models_dir") / stored_name(*preset(settings, key))
        print(f"  {store.name}: {'complete' if (store / '.complete').exists() else 'MISSING'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lr-verify", description="LR transporter-name verification")
    p.add_argument("--settings", help="path to settings.yaml (default: config/settings.yaml)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="run the merged BigQuery query and save a CSV")
    f.add_argument("--lookback-days", type=int)
    f.set_defaults(func=cmd_fetch)

    r = sub.add_parser("run", help="download images, OCR, match, write report")
    src = r.add_mutually_exclusive_group()
    src.add_argument("--input", help="csv/xlsx export of the merged query")
    src.add_argument("--from-bq", action="store_true")
    r.add_argument("--lookback-days", type=int)
    r.add_argument("--engine", choices=["easyocr", "qwen_vl", "claude", "cascade"])
    r.add_argument("--limit", type=int)
    r.add_argument("--only-mode", nargs="*", help="e.g. --only-mode 'Part Load'")
    r.add_argument("--no-cache", action="store_true", help="ignore cached OCR results")
    r.add_argument("--sample", type=int, help="verify a stratified sample of N rows (hard cap 500)")
    r.add_argument("--daily-sample", action="store_true", help="use sampling.default_size from settings")
    r.add_argument("--all", dest="all_rows", action="store_true", default=None,
                   help="verify EVERY row of the CSV: no sample, no 500 cap (sampling.all_rows)")
    r.add_argument("--archive", action="store_true",
                   help="after a successful run move the CSV from raw/incoming to raw/processed")
    r.set_defaults(func=cmd_run)

    l = sub.add_parser("learn", help="learn from reviewed workbook(s): labels, transporter memory, thresholds")
    l.add_argument("workbook", nargs="*", help="reviewed .xlsx written by `lr-verify run`; "
                   "default: every workbook in the feedback folder not learned yet")
    l.add_argument("--source", help="csv the run was made from (to locate cached OCR); default: data/raw/*.csv")
    l.add_argument("--max-batch", type=int, default=500)
    l.set_defaults(func=cmd_learn)

    c = sub.add_parser("clean", help="delete downloaded LR photos that already have a cached OCR result")
    c.add_argument("--all", action="store_true", help="delete every downloaded photo, cached or not")
    c.add_argument("--outputs-older-than", type=int, metavar="DAYS", help="also delete old reports")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(func=cmd_clean)

    o = sub.add_parser("ocr", help="debug a single image")
    o.add_argument("image")
    o.add_argument("--state", help="2-letter state code to pick OCR languages")
    o.add_argument("--system", help="system transporter name to compare against")
    o.add_argument("--engine", choices=["easyocr", "qwen_vl", "claude", "cascade"])
    o.add_argument("--no-cache", action="store_true")
    o.set_defaults(func=cmd_ocr)

    m = sub.add_parser("match", help="score two names without any image")
    m.add_argument("--system", required=True)
    m.add_argument("--ocr", required=True)
    m.set_defaults(func=cmd_match)

    v = sub.add_parser("fields", help="v2: read LR number / date / boxes / amount from the photos")
    v.add_argument("--input", help="csv of sql/lr_v2_amounts_console.sql (default: newest in raw/incoming_v2)")
    v.add_argument("--models", help="comma-separated keys of fields.models in settings.yaml "
                   "(several = bake-off); default fields.default_models")
    v.add_argument("--sample", type=int, help="read a stratified sample of N LRs (spread over FCs)")
    v.add_argument("--seed", type=int, default=20261027, help="sample seed (same seed = same photos)")
    v.add_argument("--limit", type=int)
    v.add_argument("--no-cache", action="store_true", help="read again even if a cached answer exists")
    v.add_argument("--no-fallback", action="store_true", help="do not re-read empty answers with fields.fallback_model")
    v.add_argument("--cross-check-all", action=argparse.BooleanOptionalAction, default=None,
                   help="the fallback model reads every photo (confidence 'agreed') / only the empty ones "
                        "(default: fields.cross_check_all)")
    v.add_argument("--batch-size", type=int, help="photos per GPU call (default: fields.batch_size)")
    v.set_defaults(func=cmd_fields)

    w = sub.add_parser("models", help="v2: keep the model weights in Drive and copy them to the local disk")
    w.add_argument("--models", help="keys of fields.models (default: fields.default_models + fallback_model)")
    w.add_argument("--local-dir", help="copy the models here for reading (Colab: /content/hf_models); "
                   "without it the Drive copy is only built")
    w.set_defaults(func=cmd_models)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = load_settings(args.settings)
    _setup_logging(settings, args.verbose)
    return args.func(args, settings)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
