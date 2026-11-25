"""v2 run: read LR number / date / boxes / amounts from each LR photo, with one or more models.

    one model  -> the v2 extraction report
    several    -> the bake-off: the same photos read by every model, scored against the
                  system LR number and the system LR amount / freight / CN amounts

Input is the CSV of sql/lr_v2_amounts_console.sql (one row per LR). The answers of each
model are cached per photo in cache/fields_v3/<model>/ (v3 speed branch: kept apart from the
daily v2 answers in cache/fields/, which it never overwrites; the photo orientation cache is
shared), so a run that stops (Colab timeout) continues where it left off.
"""
from __future__ import annotations

import json
import logging
import statistics
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import Settings
from .parse import (clean_reading, merge_readings, needs_fallback, prefer_system_match, score_amount,
                    score_lr)

log = logging.getLogger(__name__)

SYSTEM_COLUMNS = ["manifest_id", "fc", "state", "transport_name", "dispatch_on", "lr_number",
                  "package_count", "system_lr_amount", "freight_amount", "cn_amount", "cn_count", "orders_without_cn",
                  "lr_image_link"]


def load_v2_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"lr_number": "string"})
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ("manifest_id", "lr_number") if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing} - export sql/lr_v2_amounts_console.sql")
    df["manifest_id"] = pd.to_numeric(df["manifest_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["manifest_id"]).drop_duplicates("manifest_id")
    if "lr_image_link" not in df.columns:
        df["lr_image_link"] = None
    from ..data.loader import IMAGE_API
    df["lr_image_link"] = df["lr_image_link"].where(df["lr_image_link"].notna(),
                                                    IMAGE_API + df["manifest_id"].astype(str))
    if "lr_image_path" not in df.columns:
        df["lr_image_path"] = None
    for col in ("system_lr_amount", "freight_amount", "cn_amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    log.info("loaded %d LRs from %s", len(df), path)
    return df


class FieldsRun:
    def __init__(self, settings: Settings, models: list[str], fallback: bool = True):
        self.settings = settings
        self.models = models
        # one main model (production) = add the fallback reader; several = plain bake-off
        fb = settings.get("fields.fallback_model") if fallback and len(models) == 1 else None
        self.fallback = fb if fb and fb != models[0] else None
        self.cache_root = settings.path("paths.cache_dir") / settings.get("fields.cache_subdir", "fields_v3")
        self.orientation_dir = settings.path("paths.cache_dir") / "fields" / "_orientation"   # shared with v2
        self.orientation: dict[str, dict] = {}
        self.reviews = None                                    # fields.review.ReviewKnowledge, set by run()

    def _cache_file(self, model: str, image_path: Path) -> Path:
        return self.cache_root / model / f"{Path(image_path).stem}.json"

    # ---- reading --------------------------------------------------------------
    def orient_all(self, images: list[str], use_cache: bool = True) -> dict[str, dict]:
        """{image_path: {'rotation': deg, 'scores': {...}}}; once per photo, shared by all models."""
        from tqdm import tqdm

        from .orient import Orienter, orientation_record

        if not self.settings.get("fields.orientation.enabled", True):
            return {img: {"rotation": 0, "scores": {}} for img in images}
        folder = self.orientation_dir
        folder.mkdir(parents=True, exist_ok=True)
        orienter, out = None, {}
        for img in tqdm(images, unit="img", desc="orientation"):
            cache = folder / f"{Path(img).stem}.json"
            if use_cache and cache.exists():
                out[img] = json.loads(cache.read_text(encoding="utf-8"))
                continue
            orienter = orienter or Orienter(self.settings)
            try:
                from ..vision.preprocess import load_image
                rec = orientation_record(orienter.scores(load_image(Path(img), None, enhance=False)[0]))
            except Exception as exc:  # noqa: BLE001
                log.warning("orientation failed for %s: %s", img, exc)
                rec = {"rotation": 0, "scores": {}, "error": str(exc)}
            cache.write_text(json.dumps(rec), encoding="utf-8")
            out[img] = rec
        if orienter is not None:
            orienter.close()
        turned = sum(1 for r in out.values() if r.get("rotation"))
        log.info("orientation: %d of %d photos turned upright", turned, len(out))
        return out

    def _read_model(self, model: str, images: list[str], use_cache: bool) -> dict[str, dict]:
        from tqdm import tqdm

        from .reader import PROMPT_VERSION, FieldReader

        (self.cache_root / model).mkdir(parents=True, exist_ok=True)
        reader, done, todo = None, {}, []

        def cached_answer(img: str) -> dict | None:
            """The saved answer when it is still valid, else None (read the photo again)."""
            cache = self._cache_file(model, Path(img))
            try:
                cached = json.loads(cache.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                return None
            # an answer read sideways or with an older prompt is read again
            rotation = int(self.orientation.get(img, {}).get("rotation", 0))
            if cached.get("rotation", 0) == rotation and cached.get("prompt_version") == PROMPT_VERSION:
                return cached
            return None

        if use_cache:
            # Drive in Colab is slow per small file: check the saved answers in parallel, with a bar
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=16) as pool:
                answers = list(tqdm(pool.map(cached_answer, images), total=len(images), unit="img",
                                    desc=f"{model} saved answers"))
        else:
            answers = [None] * len(images)
        for img, cached in zip(images, answers):
            if cached is not None:
                done[img] = cached
            else:
                todo.append(img)
        log.info("%s: %d cached, %d to read", model, len(done), len(todo))
        bar = tqdm(total=len(todo), unit="img", desc=model)
        i = 0
        while i < len(todo):
            reader = reader or FieldReader(self.settings, model)
            chunk = todo[i:i + reader.batch_size]                  # batch size can drop after an OOM
            rotations = [int(self.orientation.get(img, {}).get("rotation", 0)) for img in chunk]
            for img, res in zip(chunk, reader.read_many([Path(p) for p in chunk], rotations)):
                if reader.load_seconds is not None:
                    res["model_load_seconds"] = reader.load_seconds
                if not (res.get("error") or "").startswith(("OutOfMemoryError", "RuntimeError: CUDA")):
                    self._cache_file(model, Path(img)).write_text(json.dumps(res, ensure_ascii=False),
                                                                  encoding="utf-8")
                done[img] = res
            bar.update(len(chunk))
            i += len(chunk)
        bar.close()
        if reader is not None:
            reader.close()
        secs = [r["seconds"] for img, r in done.items() if img in set(todo) and r.get("seconds") is not None]
        log.info("%s: %d photos read now, median %.1f s/photo (batch %s)", model, len(secs),
                 statistics.median(secs) if secs else 0, reader.batch_size if reader else "-")
        print(f"{model}: {len(secs)} photos read, median {statistics.median(secs) if secs else 0:.1f} s/photo")
        return done

    def read_all(self, df: pd.DataFrame, use_cache: bool = True) -> dict[str, dict[str, dict]]:
        """{model: {image_path: reader result}}; one model on the GPU at a time.
        With a fallback model, it re-reads only the photos the main model left without an
        LR number or amount (every photo when fields.cross_check_all is on)."""
        results: dict[str, dict[str, dict]] = {}
        images = [p for p in df["image_path"].dropna().unique() if Path(p).exists()]
        self.orientation = self.orient_all(images, use_cache=use_cache)
        for model in self.models:
            results[model] = self._read_model(model, images, use_cache)
        if self.fallback:
            main = results[self.models[0]]
            if self.settings.get("fields.cross_check_all", False):
                todo = images
            else:
                below = self.settings.get("fields.fallback_below_confidence")
                todo = [img for img in images
                        if needs_fallback(clean_reading((main.get(img) or {}).get("data")), below)]
            log.info("fallback %s: re-reading %d of %d photos", self.fallback, len(todo), len(images))
            results[self.fallback] = self._read_model(self.fallback, todo, use_cache) if todo else {}
        return results

    def run(self, df: pd.DataFrame, sample: int | None = None, use_cache: bool = True,
            seed: int | None = None) -> Path:
        from ..data.loader import sample_rows
        from ..ingest.downloader import ImageDownloader

        from . import review
        self.reviews, learned = review.learn(self.settings)    # ground-team reviews -> knowledge first
        if learned["workbooks"]:
            print(f"learned from reviews: {', '.join(learned['workbooks'])}  (labels {learned['labels_total']}, "
                  f"corrections {learned['corrections']}, photo names {learned['photo_names']}, "
                  f"aliases {learned['aliases']})")
        full = df                                              # every manifest: LR group totals
        if sample:
            df = sample_rows(df, sample, max_size=max(sample, 1), stratify_by="fc", seed=seed)
        df = ImageDownloader(self.settings).download_batch(df)
        results = self.read_all(df, use_cache=use_cache)
        report = self.build_report(df, results)
        checks = None
        if "Final | LR No" in report.columns:
            from .match import build_checks
            checks = build_checks(report, full, self.settings, reviews=self.reviews)
        path = self.write(report, self.summary(report), checks)
        if checks is not None:                                 # the reviewers' file, next to the detail
            from . import ground
            now = datetime.now()
            ground_path = ground.write(checks, full, path.parent, now.strftime("%Y%m%d_%H%M"),
                                       reviews=self.reviews)
            log.info("ground-team workbook -> %s", ground_path)
            print(f"ground-team workbook: {ground_path}")
            master = ground.update_master(ground.lr_flags(checks, full, now.strftime("%Y-%m-%d")),
                                          path.parent, now.strftime("%Y%m%d_%H%M"), reviews=self.reviews)
            print(f"day-wise master: {master}")
        if not self.settings.get("storage.keep_images", False):
            for p in df["image_path"].dropna().unique():
                Path(p).unlink(missing_ok=True)
        return path

    # ---- report ---------------------------------------------------------------
    def build_report(self, df: pd.DataFrame, results: dict[str, dict[str, dict]]) -> pd.DataFrame:
        rows = []
        for _, r in df.iterrows():
            row: dict[str, Any] = {c: r.get(c) for c in SYSTEM_COLUMNS if c in df.columns}
            row["download_error"] = r.get("download_error")
            row["Photo turned (deg)"] = self.orientation.get(r.get("image_path"), {}).get("rotation")
            readings = {}
            for model in self.models + ([self.fallback] if self.fallback else []):
                res = results.get(model, {}).get(r.get("image_path"))
                if res is None and model == self.fallback:
                    readings[model] = None                     # main model's reading was complete
                    continue
                res = res or {}
                rd = clean_reading(res.get("data"))
                readings[model] = rd
                self._columns(row, f"{model} | ", rd, res, r)
            if self.fallback:
                main = self.models[0]
                final = merge_readings(readings[main], readings.get(self.fallback), main, self.fallback)
                final = prefer_system_match(final, readings.get(self.fallback), self.fallback, r.get("lr_number"),
                                            [r.get("system_lr_amount"), r.get("freight_amount"),
                                             r.get("cn_amount")])
                p = "Final | "
                row[p + "Second reader used"] = "yes" if readings.get(self.fallback) is not None else "no"
                row[p + "LR No"] = final["lr_number_raw"]
                row[p + "LR No from"] = final["lr_source"]
                row[p + "LR No confidence"] = final["lr_confidence"]
                row[p + "LR Amount"] = final["lr_amount"]
                row[p + "Amount from"] = final["amount_source"]
                row[p + "Amount confidence"] = final["amount_confidence"]
                row[p + "Freight"] = final.get("freight")
                row[p + "Other charges"] = final.get("other_charges")
                row[p + "LR Date"] = final.get("lr_date") or final.get("lr_date_raw")
                row[p + "Boxes"] = final.get("boxes")
                row[p + "Is LR"] = final.get("is_lorry_receipt")
                row[p + "Transporter"] = (final.get("transporter_name")
                                          or (readings.get(self.fallback) or {}).get("transporter_name"))
                row[p + "LR check"] = score_lr(final["lr_number_raw"], r.get("lr_number"))
                row[p + "Amt vs LR Amount"] = score_amount(final, r.get("system_lr_amount"))
                row[p + "Amt vs Freight"] = score_amount(final, r.get("freight_amount"))
                row[p + "Amt vs CN"] = score_amount(final, r.get("cn_amount"))
                secs = [res.get("seconds") for m in (main, self.fallback)
                        for res in [results.get(m, {}).get(r.get("image_path"))] if res and res.get("seconds")]
                row[p + "Seconds"] = round(sum(secs), 1) if secs else None
                self._apply_correction(row, r)
            rows.append(row)
        return pd.DataFrame(rows)

    def _apply_correction(self, row: dict, r: pd.Series) -> None:
        """A reviewer already corrected this manifest ('Photo read wrong'): use the true values."""
        fix = self.reviews.correction(r.get("manifest_id")) if self.reviews is not None else None
        if not fix:
            return
        p = "Final | "
        if fix["lr_no"]:
            row[p + "LR No"], row[p + "LR No from"], row[p + "LR No confidence"] = fix["lr_no"], "reviewer", "reviewer"
            row[p + "LR check"] = score_lr(fix["lr_no"], r.get("lr_number"))
        if fix["amount"] is not None:
            row[p + "LR Amount"], row[p + "Amount from"] = fix["amount"], "reviewer"
            row[p + "Amount confidence"] = "reviewer"
            rd = {"lr_amount": fix["amount"]}
            row[p + "Amt vs LR Amount"] = score_amount(rd, r.get("system_lr_amount"))
            row[p + "Amt vs Freight"] = score_amount(rd, r.get("freight_amount"))
            row[p + "Amt vs CN"] = score_amount(rd, r.get("cn_amount"))
        if fix["transporter"]:
            row[p + "Transporter"] = fix["transporter"]
        row[p + "Is LR"] = True                                # the reviewer read an LR on it

    @staticmethod
    def _columns(row: dict, p: str, rd: dict, res: dict, r: pd.Series) -> None:
        row[p + "LR No"] = rd["lr_number_raw"]
        row[p + "LR Amount"] = rd["lr_amount"]
        row[p + "Total (as written)"] = rd["total_amount_raw"]
        row[p + "Freight"] = rd["freight"]
        row[p + "Other charges"] = rd["other_charges"]
        row[p + "Sum ok"] = rd["sum_check"]
        row[p + "Boxes"] = rd["boxes"]
        row[p + "LR Date"] = rd["lr_date"] or rd["lr_date_raw"]
        row[p + "Payment"] = rd["payment_type"]
        row[p + "Is LR"] = rd["is_lorry_receipt"]
        row[p + "Handwritten LR/Amt"] = f"{_yn(rd['lr_number_handwritten'])}/{_yn(rd['amount_handwritten'])}"
        row[p + "Transporter"] = rd.get("transporter_name")
        row[p + "Consignor"] = rd["consignor"]
        row[p + "Confidence"] = rd["confidence"]
        row[p + "LR check"] = score_lr(rd["lr_number_raw"], r.get("lr_number"))
        row[p + "Amt vs LR Amount"] = score_amount(rd, r.get("system_lr_amount"))
        row[p + "Amt vs Freight"] = score_amount(rd, r.get("freight_amount"))
        row[p + "Amt vs CN"] = score_amount(rd, r.get("cn_amount"))
        row[p + "Date gap (days)"] = _date_gap(rd["lr_date"], r.get("dispatch_on"))
        row[p + "Seconds"] = res.get("seconds")
        row[p + "Note"] = _note(res, rd)

    def summary(self, report: pd.DataFrame) -> pd.DataFrame:
        out = []
        prefixes = self.models + ([self.fallback, "Final"] if self.fallback else [])
        for model in prefixes:
            p = f"{model} | "
            if p + "LR check" not in report.columns:
                continue
            report_all, report = report, report[report[p + "LR check"].notna()]   # fallback: its rows only
            empty = pd.Series([None] * len(report), index=report.index, dtype=object)
            col = lambda name: report[p + name] if p + name in report.columns else empty  # noqa: E731
            gap = pd.to_numeric(col("Date gap (days)"), errors="coerce")   # all-empty = object dtype
            lr = report[p + "LR check"]
            lr_scored = lr[lr != "no_system"]
            fr = report[p + "Amt vs Freight"]
            cn = report[p + "Amt vs CN"]
            fr_scored, cn_scored = fr[fr != "no_system"], cn[cn != "no_system"]
            la = col("Amt vs LR Amount")
            la_scored = la[la.notna() & (la != "no_system")]
            secs = pd.to_numeric(report[p + "Seconds"], errors="coerce").dropna()
            amount_any = ((fr == "equal") | (cn == "equal"))[(fr != "no_system") | (cn != "no_system")]
            out.append({
                "Model": {"Final": f"Final ({self.models[0]} + {self.fallback} fallback)",
                          self.fallback: f"{self.fallback} (fallback rows only)"}.get(model, model),
                "Photos": int(len(report)),
                "LR No exact %": _pct(lr_scored.isin(["exact", "digits", "short"]), lr_scored),
                "LR No one digit off %": _pct(lr_scored.isin(["close", "short_close"]), lr_scored),
                "LR No not read %": _pct(lr_scored == "not_read", lr_scored),
                "Amount = system LR amount %": _pct(la_scored == "equal", la_scored),
                "Amount = Freight %": _pct(fr_scored == "equal", fr_scored),
                "Amount = CN %": _pct(cn_scored == "equal", cn_scored),
                "Amount = Freight or CN %": _pct(amount_any, amount_any),
                "System amount found anywhere on LR %": _pct(
                    fr_scored.isin(["equal", "in_lr"]), fr_scored),
                "Amount not read %": _pct(fr_scored == "not_read", fr_scored),
                "Sum check ok %": _pct(col("Sum ok") == True,  # noqa: E712
                                       col("Sum ok").dropna()),
                "Boxes read %": _pct(col("Boxes").notna(), col("Boxes")) if p + "Boxes" in report.columns else None,
                "Date read %": _pct(gap.notna(), gap) if p + "Date gap (days)" in report.columns else None,
                "Date within 7 days %": _pct(gap.abs() <= 7, gap.dropna()),
                "Garbled answers ('!!!')": int(col("Note").astype(str).str.contains("garbled").sum()),
                "Median s/photo": round(float(secs.median()), 1) if len(secs) else None,
                "Hours for 550 photos/day": round(float(secs.median()) * 550 / 3600, 1) if len(secs) else None,
            })
            if model == "Final":
                # is the confidence flag worth trusting? accuracy per confidence level
                for label in ("agreed", "disagree", "single read"):
                    part = lr_scored[report.loc[lr_scored.index, p + "LR No confidence"] == label]
                    out[-1][f"LR No exact % when '{label}' ({len(part)})"] = _pct(part.isin(["exact", "digits", "short"]), part)
                conf = report[p + "Amount confidence"]
                hit = (fr == "equal") | (cn == "equal")
                for label in ("sum checked", "agreed", "disagree", "single read"):
                    part = hit[(conf == label) & ((fr != "no_system") | (cn != "no_system"))]
                    out[-1][f"Amount = system % when '{label}' ({len(part)})"] = _pct(part, part)
            report = report_all
        return pd.DataFrame(out)

    def write(self, report: pd.DataFrame, summary: pd.DataFrame, checks: pd.DataFrame | None = None) -> Path:
        """Daily run: By FC + LR check (what ops act on) first, then the model detail sheets."""
        from openpyxl.styles import PatternFill

        from .match import action_summary

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        kind = "lr_v2_bakeoff" if len(self.models) > 1 else "lr_v2_fields"
        path = self.settings.path("paths.output_dir") / f"{kind}_{stamp}.xlsx"
        sheets: list[tuple[str, pd.DataFrame, str | None]] = []
        if checks is not None:
            sheets += [("By FC", action_summary(checks), "B2"), ("LR check", checks, "G2")]
        sheets += [("Summary", summary, "B2"), ("LRs", report, "H2"), ("How to read", _legend(), None)]
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            for name, frame, freeze in sheets:
                frame.to_excel(xl, sheet_name=name, index=False)
                ws = xl.sheets[name]
                ws.freeze_panes = freeze
                for col in ws.columns:
                    width = max(len(str(c.value or "")) for c in col[:60])
                    ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 9), 45)
                link_col = next((c for c in ws[1] if c.value == "lr_image_link"), None)
                if link_col is not None:
                    for cell in ws[link_col.column_letter][1:]:
                        if cell.value:
                            cell.hyperlink, cell.style = cell.value, "Hyperlink"
            if checks is not None:
                ws = xl.sheets["LR check"]
                from .ground import FILLS as fills
                act_col = next(c for c in ws[1] if c.value == "Action").column_letter
                for cell in ws[act_col][1:]:
                    if cell.value in fills:
                        cell.fill = PatternFill("solid", fgColor=fills[cell.value])
        log.info("v2 report -> %s", path)
        return path


def _yn(v: Any) -> str:
    return "?" if v is None else ("Y" if v else "N")


def _pct(hits: pd.Series, base: pd.Series) -> float | None:
    return round(100.0 * float(hits.sum()) / len(base), 1) if len(base) else None


def _date_gap(read: date | None, system: Any) -> int | None:
    if read is None or system is None or (isinstance(system, float) and system != system):
        return None
    try:
        sys_date = pd.to_datetime(system).date()
    except (ValueError, TypeError):
        return None
    return (read - sys_date).days


def _note(res: dict, rd: dict) -> str:
    if not res:
        return "no photo"
    if res.get("error"):
        return f"error: {res['error'][:80]}"
    if res.get("degenerate"):
        return "garbled answer ('!!!') even after retry"
    notes = []
    if res.get("retried"):
        notes.append("retried smaller image (garbled first answer)")
    if rd.get("salvaged"):
        notes.append("answer cut off, fields salvaged")
    if rd.get("is_lorry_receipt") is False:
        notes.append("model says: not an LR")
    if rd.get("own_code_as_lr"):
        notes.append("LR No was an AgroStar package / invoice code - dropped")
    return "; ".join(notes)


def _legend() -> pd.DataFrame:
    return pd.DataFrame([
        ("LR check = exact", "the LR number read from the photo equals the system LR number (digits compared)"),
        ("LR check = close", "one digit different - usually a misread handwritten digit (or a typo in the system)"),
        ("LR check = wrong / not_read", "a different number was read / nothing was read"),
        ("LR Amount", "the total written on the LR; the freight when no total is written"),
        ("Amt vs LR Amount = equal", "LR Amount on the photo equals the LR amount the team entered in the "
                                     "system at upload (within Rs 1) - the main amount check"),
        ("Amt vs Freight / CN = equal", "LR Amount equals the system freight / CN amount (within Rs 1); freight "
                                        "includes the Rs 10/20/30 per-box extra, so it is often higher"),
        ("= in_lr", "the system amount is on the LR as the freight or total, but the LR Amount is the other one"),
        ("= differs", "the LR shows a different amount (extra charges added, or a misread)"),
        ("Sum ok", "freight + other charges = total on the LR (a self-check of the reading)"),
        ("Date gap", "LR date read from the photo minus the system dispatch date, in days"),
        ("Note: garbled", "the model answered '!!!' (fp16 overflow on the T4) even on the retry"),
        ("Photo turned (deg)", "the photo was turned by this angle before reading (sideways photos)"),
        ("LR check: Action", "Re-upload photo (not an LR / missing / unreadable) > Check LR number (photo and "
                             "system differ) > Check amount (differs from the system LR amount by more than "
                             "Rs 50 and 10%) > Fill LR "
                             "number (system has none; take it from the photo) > Review (small doubt) > OK"),
        ("LR check: Manifests on this LR", "manifests that share this LR (same photo, or same FC + transporter + "
                                           "LR number within 3 days); the LR amount is compared with their total"),
        ("LR check: Amount compared with", "LR amount (system) = what the team entered at upload; freight / CN "
                                           "only when no LR amount was entered"),
        ("LR check: Amount check", "match | match (LR covers N manifests) | freight matches, LR adds charges "
                                   "(hamali etc.) | LR higher / LR lower by 'Difference (Rs)'"),
        ("LR check: Verdict", "the reviewer's verdict (System wrong - fixed / Photo read wrong / Flag not "
                              "needed); learned at the start of the next run (fields/review.py)"),
        ("LR check: Correct LR No / Correct Amount", "fill in when the photo reading is wrong: these become the "
                                                     "training labels for our own model"),
        ("Final | ... from = reviewer", "a reviewer corrected this manifest earlier; their value is used"),
        ("Final | Second reader used", "yes = the 4B re-read this photo because the 8B left the LR number or "
                                       "amount empty or rated its answer low"),
        ("Final | ... confidence", "agreed = both models read the same; disagree = both read, different values "
                                   "(check the photo); single read = one model only; sum checked = freight + "
                                   "charges add up to the total on the LR"),
        ("cn_amount", "sum of the freight credit notes of the LR's orders (empty = no CN yet)"),
        ("freight_amount", "sum of delivery_shippingpackage.freight_charge of the LR's packages (after the "
                           "per-box extra)"),
        ("system_lr_amount", "delivery_shippingmanifest.lorry_amount: the LR amount entered at upload"),
    ], columns=["Column / value", "Meaning"])
