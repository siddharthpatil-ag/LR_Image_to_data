"""End-to-end orchestration:

    BigQuery / CSV  ->  download images  ->  OCR (cached)  ->  pick transporter
    ->  fuzzy-match vs system name  ->  verification report (csv + xlsx)
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from .config import Settings
from .extract.transporter import TransporterExtractor
from .ingest.downloader import ImageDownloader
from .learn.memory import TransporterMemory
from .match.fuzzy import NameMatcher
from .schemas import Extraction, MatchResult
from .vision.registry import get_engine

log = logging.getLogger(__name__)


import re

# OCR mangles single words ('Tnx Invoice'), so we count several invoice-only phrases
_INVOICE_MARKER = re.compile(
    r"t[a-z]x invoice|bill o. supply|system generated invoice|original for|for supplier|"
    r"\birn no|bill to|ship to|order number|order date|invoice number|invoice date|"
    r"warehouse plot|licen[cs]e no|place of supply|agro ?star", re.I)
_INVOICE_MIN_HITS = 3


def _discard(image_path: Path) -> None:
    """Remove a downloaded LR photo once its OCR result is cached. Re-downloaded on demand."""
    try:
        if image_path.exists():
            image_path.unlink()
    except OSError as exc:
        log.debug("could not delete %s: %s", image_path, exc)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "UNKNOWN"


def _text(value: Any) -> str:
    """Cell -> clean string ('' for None / NaN / pandas NA)."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


REPORT_COLUMNS = [
    "package_code", "order_code", "manifest_id", "fc", "state", "store_name",
    "dispatch_on", "lr_update_date", "transport_name", "lr_number", "mode",
    "delivery_status", "lr_transporter_name", "lr_transporter_name_latin",
    "match_score", "verdict", "remarks", "learned_reason", "best_ocr_line", "best_ocr_line_score",
    "second_opinion", "lr_image_link", "engine", "lr_number_on_image", "candidates", "ocr_confidence",
    "image_path", "ocr_error", "download_error",
]

# review columns the ops team fills in (read back by `lr-verify learn`)
REVIEW_COLUMNS = ["Human Verdict", "Correct Transporter Name", "Reviewer Note"]
HUMAN_VERDICTS = ["Match", "Not Match", "Not an LR", "No name on LR", "Private vehicle"]

# plain-language remark for the ops team, derived from the verdict
REMARKS = {
    "MATCH": "Matched",
    "MISMATCH": "Not Matched",
    "REVIEW": "Need Human Review",
    "NOT_AN_LR": "Need Human Review - image is not an LR",
    "NO_SYSTEM_NAME": "Need Human Review - no transporter name in system",
    "NO_TEXT": "Need Human Review - no readable text on image",
    "ERROR": "Need Human Review - image could not be processed",
}

# friendly headers for the Excel sheet
EXCEL_HEADERS = {
    "package_code": "Package Code", "order_code": "Order Code", "manifest_id": "Manifest ID",
    "fc": "FC", "state": "State", "store_name": "Store Name", "dispatch_on": "Dispatch Date",
    "lr_update_date": "LR Update Date", "transport_name": "Transporter (System)",
    "lr_number": "LR Number (System)", "mode": "Mode", "delivery_status": "Delivery Status",
    "lr_transporter_name": "Transporter on LR Image", "lr_transporter_name_latin": "Transporter on LR (English)",
    "match_score": "Match Score", "verdict": "Verdict", "remarks": "Remarks",
    "learned_reason": "Learned From Reviews", "second_opinion": "Second Reader (Qwen)",
    "best_ocr_line": "Evidence (text found on LR)", "best_ocr_line_score": "Evidence Score",
    "lr_image_link": "LR Image Link", "engine": "Engine", "lr_number_on_image": "LR Number on Image",
    "candidates": "Other Names Seen", "ocr_confidence": "OCR Confidence", "image_path": "Local Image",
    "ocr_error": "OCR Error", "download_error": "Download Error",
}


class VerificationPipeline:
    def __init__(self, settings: Settings, engine: str | None = None):
        self.settings = settings
        self.engine_name = (engine or settings.get("ocr.engine", "easyocr")).lower()
        self.cache_dir = settings.path("paths.cache_dir")
        self.output_dir = settings.path("paths.output_dir")
        self.downloader = ImageDownloader(settings)
        self.extractor = TransporterExtractor(
            top_region_frac=settings.get("extraction.top_region_frac", 0.35),
            min_chars=settings.get("extraction.min_chars", 3),
            max_chars=settings.get("extraction.max_chars", 70),
            top_k=settings.get("extraction.top_k", 5),
        )
        self.matcher = NameMatcher(
            weights=settings.get("matching.weights"), thresholds=settings.get("matching.thresholds"),
        )
        self.memory = TransporterMemory(settings.path("paths.knowledge_dir") / "transporter_memory.json")
        # images are only needed until their OCR result is cached; by default they are
        # deleted right after (the cache JSON, ~10 KB, is what every later step uses)
        self.keep_images = bool(settings.get("storage.keep_images", False))
        self.split_by = settings.get("output.split_by") or None       # e.g. "fc" or "state"
        self._engines: dict[str, Any] = {}
        self.second_engine = self._second_pass_engine(settings)
        sp = settings.get("ocr.second_pass") or {}
        self.second_apply_to = {v.upper() for v in sp.get("apply_to", ["REVIEW", "MISMATCH", "NO_TEXT"])}
        self.second_min_conf = float(sp.get("min_confidence_to_overrule", 0.85))
        self.second_stats = {"images": 0, "changed": 0, "seconds": 0.0}
        self._second_seen: set[str] = set()

    @staticmethod
    def _second_pass_engine(settings: Settings) -> str | None:
        """Engine that re-reads the photos the first engine could not settle.
        LR_SECOND_PASS=off|qwen_vl overrides ocr.second_pass.engine; with
        only_with_gpu (default) it is skipped on a machine without CUDA."""
        import os
        sp = settings.get("ocr.second_pass") or {}
        name = (os.getenv("LR_SECOND_PASS") or sp.get("engine") or "").strip().lower()
        if name in {"", "off", "none", "false", "0"}:
            return None
        if sp.get("only_with_gpu", True):
            try:
                import torch
                if not torch.cuda.is_available():
                    log.info("second pass (%s) skipped: no GPU on this machine", name)
                    return None
            except ImportError:
                return None
        return name

    # ---- engines + cache ------------------------------------------------------
    def _engine(self, name: str):
        if name not in self._engines:
            self._engines[name] = get_engine(name, self.settings)
        return self._engines[name]

    def _cache_path(self, engine: str, image_path: Path) -> Path:
        d = self.cache_dir / engine
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{image_path.stem}.json"

    def _ocr(self, engine: str, image_path: Path, hints: dict[str, Any], use_cache: bool = True) -> Extraction:
        cpath = self._cache_path(engine, image_path)
        ext: Extraction | None = None
        if use_cache and cpath.exists():
            try:
                ext = Extraction.from_dict(json.loads(cpath.read_text(encoding="utf-8")))
                if ext.error and engine != "easyocr":   # e.g. a GPU hiccup: try again
                    ext = None
            except Exception:  # noqa: BLE001  (corrupt cache -> recompute)
                ext = None
        if ext is None:
            ext = self._engine(engine).safe_extract(image_path, hints)
            cpath.write_text(json.dumps(ext.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        if ext.error is None and engine == "easyocr":
            # heuristics are cheap: always recompute them on the cached raw lines so
            # extractor improvements apply without re-running OCR
            ext.transporter_name = ext.transporter_name_latin = None
            ext.candidates, ext.confidence = [], None
            ext = self.extractor.apply(ext)
        elif ext.error is None and not ext.candidates:
            self.extractor.apply(ext)
        return ext

    # ---- per-image verification ----------------------------------------------
    def verify_image(self, image_path: Path, system_name: str, hints: dict[str, Any],
                     use_cache: bool = True) -> tuple[Extraction, MatchResult]:
        """Runs the configured engine. 'cascade' = easyocr first, escalate to Claude
        when the local result is not a confident MATCH."""
        store = hints.get("store_name")
        if self.engine_name == "cascade":
            ext = self._ocr("easyocr", image_path, hints, use_cache)
            res = self._match(ext, system_name, store)
            if res.verdict == "MATCH" or not self.settings.anthropic_api_key:
                return ext, res
            ext2 = self._ocr("claude", image_path, hints, use_cache)
            if ext2.error:
                return ext, res
            return ext2, self._match(ext2, system_name, store)
        ext = self._ocr(self.engine_name, image_path, hints, use_cache)
        res = self._match(ext, system_name, store)
        if (self.second_engine and self.second_engine != self.engine_name
                and res.verdict in self.second_apply_to and system_name):
            ext2 = self._ocr(self.second_engine, image_path, hints, use_cache)
            ext, res = self._combine(ext, res, ext2, system_name, store)
        return ext, res

    def _combine(self, ext: Extraction, res: MatchResult, ext2: Extraction, system_name: str,
                 store: str | None) -> tuple[Extraction, MatchResult]:
        """Second reader (Qwen) vs first reader (EasyOCR). Qwen is never told the
        expected name, so its MATCH is independent evidence and wins. It can also turn
        an unclear first read into a clear one; otherwise the first result stands."""
        if ext2.image_path not in self._second_seen:      # several packages share one photo
            self._second_seen.add(ext2.image_path)
            self.second_stats["images"] += 1
            self.second_stats["seconds"] += float(ext2.meta.get("seconds") or 0)
        if ext2.error:
            res.details["second_pass"] = f"{ext2.engine} failed: {ext2.error[:120]}"
            return ext, res
        res2 = self._match(ext2, system_name, store)
        read = ext2.transporter_name_latin or ext2.transporter_name or "no name"
        note = f"{ext2.engine} read '{read}' -> {res2.verdict} {res2.score:.0f}"
        take_second = (
            res2.verdict == "MATCH"
            or (res.verdict == "NO_TEXT" and res2.verdict not in {"ERROR", "NO_TEXT"})
            or (res.verdict == "MISMATCH" and res2.verdict == "REVIEW")
            or (res.verdict == "REVIEW" and res2.verdict == "MISMATCH"
                and bool(ext2.transporter_name) and (ext2.confidence or 0) >= self.second_min_conf
                # Qwen sometimes names the consignor (AgroStar / ULink Agritech) as the
                # transporter; that is not evidence against the system transporter
                and not any(self.extractor.is_foreign_line(n) for n in
                            (ext2.transporter_name, ext2.transporter_name_latin) if n))
        )
        if take_second:
            if res2.verdict != res.verdict:
                self.second_stats["changed"] += 1
            res2.details["second_pass"] = f"{note} (used; first read {res.verdict} {res.score:.0f})"
            return ext2, res2
        res.details["second_pass"] = f"{note} (first read kept)"
        return ext, res

    def _match(self, ext: Extraction, system_name: str, store_name: str | None = None) -> MatchResult:
        if ext.error:
            return MatchResult(system_name, None, 0.0, "ERROR", details={"error": ext.error})
        name = ext.transporter_name_latin or ext.transporter_name
        # lines the matcher may search: drop consignor/consignee rows and AgroStar's
        # own invoice labels (they contain the system name by construction), and
        # anything that is really the store (consignee) name.
        texts = [ln.text for ln in ext.lines if not self.extractor.is_foreign_line(ln.text)]
        if store_name and isinstance(store_name, str) and store_name.strip():
            texts = [t for t in texts if self.matcher.score_pair(store_name, t).score < 85]
        # also let the matcher see every candidate (letterhead might be #2)
        texts += [c["text"] for c in ext.candidates if c.get("text")]
        if ext.transporter_name and ext.transporter_name != name:
            texts.append(ext.transporter_name)
        res = self.matcher.match(system_name, name, texts)
        res = self._apply_memory(res, ext, system_name, texts)
        # the team sometimes uploads AgroStar's own tax invoice instead of the LR
        # only the upper part of the photo counts: an LR often lies on top of the
        # invoice, and that invoice must not disqualify the LR above it
        upper = [ln.text for ln in ext.lines
                 if not ext.image_h or ln.y_center <= 0.45 * ext.image_h]
        if res.verdict != "MATCH" and len(_INVOICE_MARKER.findall("\n".join(upper))) >= _INVOICE_MIN_HITS:
            res.verdict = "NOT_AN_LR"
            res.details["reason"] = "image looks like the AgroStar tax invoice, not a lorry receipt"
        return res

    def _apply_memory(self, res: MatchResult, ext: Extraction, system_name: str,
                      texts: list[str]) -> MatchResult:
        """What reviewers taught the model overrides the fuzzy score:
        1. a GST / phone number on the LR that belongs to a known transporter
        2. a letterhead name reviewers confirmed as an alias of the system transporter
        3. a pair reviewers confirmed as wrong"""
        if not system_name or res.verdict in {"ERROR", "NO_SYSTEM_NAME"}:
            return res
        from .learn.memory import fingerprint_text, memory_key

        sys_key = memory_key(system_name)
        owner = self.memory.fingerprint_owner(fingerprint_text(ext))
        if owner:
            key, kind, value, seen = owner
            who = self.memory.display_name(key)
            strong = seen >= 2
            if key == sys_key and (strong or res.verdict == "REVIEW"):
                res.verdict, res.score = "MATCH", max(res.score, 99.0 if strong else 90.0)
                res.details["learned"] = f"{kind} {value} on the LR belongs to {who} (seen {seen}x)"
                return res
            if key != sys_key and strong:
                res.verdict, res.score = "MISMATCH", min(res.score, 20.0)
                res.extracted_name = res.extracted_name or who
                res.details["learned"] = f"{kind} {value} on the LR belongs to {who} (seen {seen}x)"
                return res
            if key != sys_key and res.verdict == "MATCH":
                res.verdict = "REVIEW"      # weak conflicting evidence: let a human look
                res.details["learned"] = f"{kind} {value} was once seen on a {who} LR"
        hit = self.memory.alias_hit(system_name, texts)
        if hit:
            alias, text, score = hit
            res.verdict, res.score = "MATCH", max(res.score, 95.0)
            res.details["learned"] = f"'{text}' matches confirmed alias '{alias}'"
            return res
        if res.verdict in {"MATCH", "REVIEW"} and self.memory.is_negative(system_name, res.extracted_name):
            res.verdict, res.score = "MISMATCH", min(res.score, 40.0)
            res.details["learned"] = f"'{res.extracted_name}' was confirmed NOT to be {system_name}"
        return res

    # ---- batch -------------------------------------------------------------------
    def run(self, df: pd.DataFrame, limit: int | None = None, use_cache: bool = True,
            write_report: bool = True, sample: int | None = None,
            all_rows: bool | None = None) -> pd.DataFrame:
        max_size = int(self.settings.get("sampling.max_size", 500))
        if all_rows is None:
            all_rows = bool(self.settings.get("sampling.all_rows", False))
        if all_rows:
            # every row of the CSV, no sampling and no 500 cap (sampling.all_rows / --all)
            log.info("all_rows on - verifying all %d rows of the CSV (no sample, no cap)", len(df))
            sample = None
        elif not sample and len(df) > max_size:
            # "all rows" still means the hard cap: a stratified batch of max_size, not head()
            log.warning("%d rows exceed the hard cap of %d - verifying a stratified batch of %d "
                        "(run again tomorrow with a fresh export for the rest)", len(df), max_size, max_size)
            sample = max_size
        if sample:
            from .data.loader import sample_rows
            df = sample_rows(df, sample, max_size=max_size,
                             stratify_by=self.settings.get("sampling.stratify_by", "fc"))
        if limit:
            df = df.head(limit)
        df = self.downloader.download_batch(df)

        records: list[dict[str, Any]] = []
        groups = df.groupby("image_path", sort=False)
        log.info("verifying %d rows / %d unique images with engine=%s", len(df), groups.ngroups, self.engine_name)
        for image_path, grp in tqdm(groups, total=groups.ngroups, unit="img"):
            first = grp.iloc[0]
            if _text(first.get("download_error")):
                for _, row in grp.iterrows():
                    records.append(self._record(row, None, MatchResult(
                        _text(row.get("transport_name")), None, 0.0, "ERROR"), None))
                continue
            for _, row in grp.iterrows():
                system_name = _text(row.get("transport_name"))
                hints = {"state": _text(row.get("state")) or None, "fc": _text(row.get("fc")) or None,
                         "store_name": _text(row.get("store_name")) or None,
                         "system_name": system_name or None, "lr_number": _text(row.get("lr_number")) or None}
                ext, res = self.verify_image(Path(image_path), system_name, hints, use_cache)
                records.append(self._record(row, ext, res, ext.engine))
            if not self.keep_images and ext is not None and not ext.error:
                _discard(Path(image_path))

        if self.second_stats["images"]:
            st = self.second_stats
            log.info("second pass (%s): re-read %d images, changed %d verdicts, %.0f s model time (%.1f s/image)",
                     self.second_engine, st["images"], st["changed"], st["seconds"],
                     st["seconds"] / max(st["images"], 1))
        report = pd.DataFrame.from_records(records)
        report["remarks"] = report["verdict"].map(REMARKS).fillna("Need Human Review")
        report = report[[c for c in REPORT_COLUMNS if c in report.columns]]
        if write_report:
            self.write_report(report)
        return report

    @staticmethod
    def _record(row: pd.Series, ext: Extraction | None, res: MatchResult, engine: str | None) -> dict[str, Any]:
        rec = row.to_dict()
        rec.update({
            "engine": engine,
            "lr_transporter_name": ext.transporter_name if ext else None,
            "lr_transporter_name_latin": ext.transporter_name_latin if ext else None,
            "lr_number_on_image": ext.lr_number if ext else None,
            "match_score": res.score,
            "verdict": res.verdict,
            "best_ocr_line": res.best_ocr_line,
            "best_ocr_line_score": res.best_ocr_line_score,
            "learned_reason": res.details.get("learned"),
            "second_opinion": res.details.get("second_pass"),
            "candidates": json.dumps([c.get("text") for c in ext.candidates], ensure_ascii=False) if ext else None,
            "ocr_confidence": ext.confidence if ext else None,
            "ocr_error": ext.error if ext else None,
        })
        return rec

    # ---- report ------------------------------------------------------------------
    def write_report(self, report: pd.DataFrame) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = self.output_dir / f"lr_verification_{stamp}"
        report.to_csv(base.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        try:
            self.write_excel(report, base.with_suffix(".xlsx"))
        except Exception as exc:  # noqa: BLE001
            log.warning("xlsx export skipped: %s", exc)
        if self.split_by and self.split_by in report.columns:
            # one workbook per FC / state in its own sub-folder, for teams that only
            # review their own region (output.split_by in settings.yaml)
            for value, part in report.groupby(report[self.split_by].fillna("UNKNOWN").astype(str)):
                folder = self.output_dir / self.split_by / _safe_name(value)
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    self.write_excel(part, folder / f"lr_verification_{stamp}.xlsx")
                except Exception as exc:  # noqa: BLE001
                    log.warning("xlsx export for %s=%s skipped: %s", self.split_by, value, exc)
        counts = report["verdict"].value_counts().to_dict() if "verdict" in report else {}
        log.info("report -> %s.csv  verdicts=%s", base, counts)
        return base.with_suffix(".csv")

    @staticmethod
    def write_excel(report: pd.DataFrame, path: Path) -> Path:
        """Ops-friendly workbook: a Summary sheet (states x remarks) and one sheet per
        state with one row per package, review rows first."""
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.datavalidation import DataValidation

        order = {"Need Human Review": 0, "Not Matched": 1, "Matched": 2}
        sheet = report.copy()
        sheet["state"] = sheet["state"].map(_text).replace("", "Unknown") if "state" in sheet else "Unknown"
        sheet["_o"] = sheet["remarks"].str.split(" - ").str[0].map(order).fillna(0)
        sheet = sheet.sort_values(["_o", "fc", "package_code"]).drop(columns="_o")
        front = ["package_code", "order_code", "manifest_id", "fc", "state", "store_name", "dispatch_on",
                 "lr_update_date", "transport_name", "lr_number", "lr_transporter_name",
                 "lr_transporter_name_latin", "match_score", "remarks"]
        back = ["learned_reason", "second_opinion", "best_ocr_line", "lr_image_link", "mode", "delivery_status", "verdict",
                "candidates", "engine", "image_path"]
        sheet = sheet[[c for c in front + back if c in sheet.columns]].rename(columns=EXCEL_HEADERS)
        pos = list(sheet.columns).index("Remarks") + 1
        for i, col in enumerate(REVIEW_COLUMNS):          # empty review columns right after Remarks
            sheet.insert(pos + i, col, "")

        # Summary: one row per state, one column per remark (Matched, Not Matched, ...)
        remark_order = [r for r in dict.fromkeys(REMARKS.values()) if r in set(sheet["Remarks"])]
        remark_order += sorted(set(sheet["Remarks"].dropna()) - set(remark_order))
        summary = (pd.crosstab(sheet["State"], sheet["Remarks"])
                   .reindex(columns=remark_order, fill_value=0))
        summary["Total"] = summary.sum(axis=1)
        summary = summary.sort_values("Total", ascending=False)
        summary.loc["Grand Total"] = summary.sum()
        summary["Matched %"] = (summary.get("Matched", 0) / summary["Total"]).round(3)
        summary = summary.rename_axis("State").reset_index()
        summary.columns.name = None

        # sheet names: max 31 chars, no []:*?/\ , unique, never "Summary"
        tabs: dict[str, pd.DataFrame] = {}
        for state in summary["State"][:-1]:
            name = re.sub(r"[\[\]:*?/\\]", "-", str(state)).strip()[:31] or "Unknown"
            base, n = name, 2
            while name.lower() in {t.lower() for t in tabs} | {"summary"}:
                name = f"{base[:28]} {n}"
                n += 1
            tabs[name] = sheet[sheet["State"] == state]

        fills = {"Matched": "C6EFCE", "Not Matched": "FFC7CE", "Need Human Review": "FFEB9C"}
        cols = list(sheet.columns)
        rem_col = cols.index("Remarks") + 1
        hv_col = get_column_letter(cols.index("Human Verdict") + 1)

        def _style(ws) -> None:
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            ws.freeze_panes = "B2" if ws.title == "Summary" else "A2"
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)), start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 60)

        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            summary.to_excel(xw, sheet_name="Summary", index=False)
            ws = xw.sheets["Summary"]
            _style(ws)
            for i, name in enumerate(summary.columns, start=1):
                key = str(name).split(" - ")[0]
                if key in fills:
                    ws.cell(row=1, column=i).fill = PatternFill("solid", fgColor=fills[key])
                if name == "Matched %":
                    for row in range(2, ws.max_row + 1):
                        ws.cell(row=row, column=i).number_format = "0.0%"
            for cell in ws[ws.max_row]:                  # Grand Total row
                cell.font = Font(bold=True)

            for name, part in tabs.items():
                part.to_excel(xw, sheet_name=name, index=False)
                ws = xw.sheets[name]
                _style(ws)
                for row in range(2, ws.max_row + 1):
                    cell = ws.cell(row=row, column=rem_col)
                    key = str(cell.value).split(" - ")[0]
                    if key in fills:
                        cell.fill = PatternFill("solid", fgColor=fills[key])
                # dropdown for the reviewer's verdict + highlighted review columns
                dv = DataValidation(type="list", formula1='"' + ",".join(HUMAN_VERDICTS) + '"', allow_blank=True,
                                    showErrorMessage=True, errorTitle="Human Verdict",
                                    error="Pick one of: " + ", ".join(HUMAN_VERDICTS))
                ws.add_data_validation(dv)
                dv.add(f"{hv_col}2:{hv_col}{max(ws.max_row, 2)}")
                for col_name in REVIEW_COLUMNS:
                    c = cols.index(col_name) + 1
                    ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="DDEBF7")
                    ws.column_dimensions[get_column_letter(c)].width = 24
                ws.auto_filter.ref = ws.dimensions
        return path
