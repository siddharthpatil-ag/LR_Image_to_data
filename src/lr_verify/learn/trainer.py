"""`lr-verify learn`: turn reviewed workbooks into model knowledge.

1. parse the reviewer's verdicts
2. append them to the master label store   data/feedback/labels_master.csv
3. update the transporter memory            data/knowledge/transporter_memory.json
4. re-tune the match / review thresholds    config/learned.yaml  (only with enough labels)
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from ..config import Settings
from ..schemas import Extraction
from .feedback import Feedback, parse_feedback_workbook
from .memory import TransporterMemory, fingerprint_text

log = logging.getLogger(__name__)

MAX_BATCH = 500                 # never learn from more rows than this in one go
MIN_LABELS_FOR_TUNING = 50      # below this the thresholds are only reported, not changed


class Trainer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.feedback_dir = settings.path("paths.feedback_dir")
        self.knowledge_dir = settings.path("paths.knowledge_dir")
        self.cache_dir = settings.path("paths.cache_dir")
        self.labels_path = self.feedback_dir / "labels_master.csv"
        self.learned_path = settings.learned_path                 # <knowledge_dir>/learned.yaml
        self.ledger_path = self.feedback_dir / "learned_workbooks.txt"
        self.memory = TransporterMemory(self.knowledge_dir / "transporter_memory.json")

    # ---- helpers ------------------------------------------------------------
    def _image_stem(self, fb: Feedback, source_rows: pd.DataFrame | None) -> str | None:
        """Recover the cached-OCR file name for a reviewed row."""
        if fb.image_path:
            return Path(fb.image_path).stem
        if source_rows is not None and fb.package_code in source_rows.index:
            lr_path = source_rows.loc[fb.package_code]
            if isinstance(lr_path, pd.Series):
                lr_path = lr_path.iloc[0]
            if isinstance(lr_path, str) and lr_path.strip():
                return hashlib.sha1(lr_path.strip().encode()).hexdigest()[:16]
        if fb.manifest_id:
            return f"manifest_{fb.manifest_id}"
        return None

    def _load_extraction(self, stem: str | None) -> Extraction | None:
        if not stem:
            return None
        for engine_dir in sorted(self.cache_dir.glob("*")):
            p = engine_dir / f"{stem}.json"
            if p.exists():
                try:
                    return Extraction.from_dict(json.loads(p.read_text(encoding="utf-8")))
                except Exception:  # noqa: BLE001
                    return None
        return None

    def _source_index(self, source_csv: Path | None) -> pd.DataFrame | None:
        files = [source_csv] if source_csv else sorted(self.settings.path("paths.raw_dir").glob("*.csv"))
        frames = []
        for f in files:
            try:
                df = pd.read_csv(f, usecols=lambda c: c in {"package_code", "lr_image_path"})
                if "lr_image_path" in df.columns:
                    frames.append(df)
            except Exception:  # noqa: BLE001
                continue
        if not frames:
            return None
        all_rows = pd.concat(frames).drop_duplicates("package_code").set_index("package_code")
        return all_rows["lr_image_path"]

    # ---- main ---------------------------------------------------------------
    def pending_workbooks(self) -> list[Path]:
        """Reviewed workbooks in the feedback folder that have not been learned yet."""
        done = set()
        if self.ledger_path.exists():
            done = {ln.strip() for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
        from ..fields.review import is_v2_review          # v2 reviews are learned by fields/review.py
        books = sorted(p for p in self.feedback_dir.glob("*.xlsx")
                       if not p.name.startswith("~$") and not is_v2_review(p))
        return [p for p in books if p.name not in done]

    def learn_all(self, max_batch: int = MAX_BATCH) -> list[dict]:
        """Learn every pending workbook and record it in learned_workbooks.txt."""
        summaries = []
        for wb in self.pending_workbooks():
            summaries.append(self.learn(wb, None, max_batch))
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(wb.name + "\n")
        return summaries

    def learn(self, workbook: Path, source_csv: Path | None = None, max_batch: int = MAX_BATCH) -> dict:
        feedback = parse_feedback_workbook(workbook)
        if len(feedback) > max_batch:
            log.warning("%d reviewed rows > batch cap %d; using the first %d", len(feedback), max_batch, max_batch)
            feedback = feedback[:max_batch]
        src = self._source_index(source_csv)

        label_rows, counts = [], {"Match": 0, "Not Match": 0, "other": 0, "no_ocr_cache": 0}
        for fb in feedback:
            stem = self._image_stem(fb, src)
            ext = self._load_extraction(stem)
            read_names = [n for n in (fb.model_read_name, ext.transporter_name if ext else None,
                                      ext.transporter_name_latin if ext else None) if n]
            if ext:
                read_names += [c.get("text") for c in ext.candidates[:3] if c.get("text")]
            else:
                counts["no_ocr_cache"] += 1

            if fb.human_verdict == "Match" and fb.system_name:
                self.memory.learn_match(fb.system_name, fingerprint_text(ext) if ext else "", read_names,
                                        fb.correct_name, stem)
                counts["Match"] += 1
            elif fb.human_verdict == "Not Match" and fb.system_name:
                self.memory.learn_mismatch(fb.system_name, read_names, fb.correct_name, stem)
                counts["Not Match"] += 1
            else:
                if stem:
                    self.memory.record_image(stem, fb.human_verdict)
                counts["other"] += 1

            label_rows.append({
                "reviewed_on": datetime.now().strftime("%Y-%m-%d"), "workbook": workbook.name,
                "package_code": fb.package_code, "manifest_id": fb.manifest_id, "image_id": stem,
                "system_name": fb.system_name, "human_verdict": fb.human_verdict,
                "correct_name": fb.correct_name, "model_verdict": fb.model_verdict,
                "model_score": fb.model_score, "model_read_name": fb.model_read_name, "note": fb.note,
            })

        self.memory.save()
        labels = self._append_labels(pd.DataFrame(label_rows))
        tuning = self.tune_thresholds(labels)
        summary = {"workbook": workbook.name, "rows_learned": len(feedback), **counts,
                   "memory": self.memory.stats(), "labels_total": len(labels), "thresholds": tuning}
        log.info("learned: %s", summary)
        return summary

    def _append_labels(self, new: pd.DataFrame) -> pd.DataFrame:
        if self.labels_path.exists():
            old = pd.read_csv(self.labels_path)
            # a newer review of the same package replaces the old one
            old = old[~old["package_code"].isin(new["package_code"])]
            new = pd.concat([old, new], ignore_index=True)
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        new.to_csv(self.labels_path, index=False, encoding="utf-8-sig")
        return new

    # ---- threshold tuning ------------------------------------------------------
    def tune_thresholds(self, labels: pd.DataFrame) -> dict:
        """Precision-first: the MATCH threshold must sit above every reviewed non-match
        score; the REVIEW threshold goes as low as the lowest reviewed true match
        (bounded). Applied only once there are enough labels."""
        df = labels.dropna(subset=["model_score"])
        df = df[df["human_verdict"].isin(["Match", "Not Match"])]
        current = {"match": float(self.settings.get("matching.thresholds.match", 85)),
                   "review": float(self.settings.get("matching.thresholds.review", 60))}
        if df.empty:
            return {"applied": False, "reason": "no scored labels", **current}
        non_match_max = float(df.loc[df["human_verdict"] == "Not Match", "model_score"].max() or 0)
        match_min = float(df.loc[df["human_verdict"] == "Match", "model_score"].min() or 100)
        suggested = {
            "match": round(min(max(non_match_max + 0.5, 80.0), 95.0), 1),
            "review": round(min(max(match_min - 0.5, 45.0), 75.0), 1),
        }
        suggested["review"] = min(suggested["review"], suggested["match"] - 5)
        n = int(len(df))
        if n < MIN_LABELS_FOR_TUNING:
            return {"applied": False, "reason": f"only {n} scored labels (< {MIN_LABELS_FOR_TUNING})",
                    "suggested": suggested, **current}
        self.learned_path.parent.mkdir(parents=True, exist_ok=True)
        self.learned_path.write_text(yaml.safe_dump({
            "matching": {"thresholds": suggested},
            "_meta": {"tuned_on": datetime.now().isoformat(timespec="seconds"), "labels": n},
        }), encoding="utf-8")
        return {"applied": True, "labels": n, **suggested}
