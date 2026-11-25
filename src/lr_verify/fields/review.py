"""v2 learning from the ground team's reviews of LR_check_<stamp>.xlsx.

The reviewer picks a Verdict per LR (dropdown on the LR check sheet):

    System wrong - fixed : the flag was right, the system entry was wrong and has been corrected
    Photo read wrong     : the model misread the photo; Correct LR No / Amount / Transporter hold the truth
    Flag not needed      : photo reading and system are both fine (e.g. same company, legit difference)

Every run (and `lr-verify learn`) picks up reviewed workbooks from the feedback and output folders,
adds their rows to <feedback_dir>/v2_labels.csv (newest review of a manifest wins) and learns:

    * corrected values replace the model's reading when the same manifest is read again
    * Correct Transporter -> that photo spelling maps to the correct name from now on
    * Flag not needed on a transporter -> that photo name counts as the system transporter
    * Flag not needed on LR no / amount -> the same flag on the same manifest is not raised again
    * LR_v2_review_report.xlsx (output folder): how often the model was right, per field /
      transporter / state, and the list of misreads (to spot patterns worth a prompt change)
    * the labels are the training data for the later fine-tune of our own model
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .parse import lr_digits, parse_amount

log = logging.getLogger(__name__)

SYSTEM_WRONG, PHOTO_WRONG, NOT_NEEDED = "System wrong - fixed", "Photo read wrong", "Flag not needed"
VERDICTS = [SYSTEM_WRONG, PHOTO_WRONG, NOT_NEEDED]
LABELS_FILE = "v2_labels.csv"
LEDGER_FILE = "learned_v2_workbooks.txt"
REPORT_FILE = "LR_v2_review_report.xlsx"
SHEET = "LR check"
_COLS = {"Manifest ID": "manifest_id", "Action": "action", "State": "state", "FC": "fc",
         "Transporter (system)": "system_transporter", "Transporter (on photo)": "photo_transporter",
         "LR No (system)": "system_lr_no", "LR No (on photo)": "photo_lr_no",
         "LR Amount (on photo)": "photo_amount", "LR Amount (system)": "system_lr_amount",
         "Freight (system)": "system_freight", "CN (system)": "system_cn",
         "Verdict": "verdict", "Correct LR No": "correct_lr_no", "Correct Amount": "correct_amount",
         "Correct Transporter": "correct_transporter", "Reviewer Note": "note"}


def _blank(v: Any) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "nan", "None", "NaT")


def norm_verdict(v: Any) -> str | None:
    if _blank(v):
        return None
    t = re.sub(r"[^a-z]", "", str(v).lower())
    if t.startswith("system"):
        return SYSTEM_WRONG
    if t.startswith(("photo", "model", "readwrong", "misread")):
        return PHOTO_WRONG
    if t.startswith(("flag", "notneeded", "ok", "fine", "correct")):
        return NOT_NEEDED
    return None


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def is_v2_review(path: Path) -> bool:
    """A ground-team LR_check workbook (any name), not a v1 verification report."""
    if path.name.startswith("~$") or path.suffix.lower() != ".xlsx":
        return False
    if path.name.startswith("LR_check_") and not path.name.startswith("LR_check_master"):
        return True
    try:
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True)
        names = set(wb.sheetnames)
        wb.close()
        return SHEET in names and "Packages" in names
    except Exception:  # noqa: BLE001
        return False


def parse_review(path: Path) -> pd.DataFrame:
    """Rows of the LR check sheet that carry a Verdict, with plain column names."""
    df = pd.read_excel(path, sheet_name=SHEET, dtype=object)
    if "Verdict" not in df.columns or "Manifest ID" not in df.columns:
        return pd.DataFrame(columns=list(_COLS.values()))
    df = df[[c for c in _COLS if c in df.columns]].rename(columns=_COLS)
    df["verdict"] = df["verdict"].map(norm_verdict)
    df = df[df["verdict"].notna()].copy()
    df["manifest_id"] = pd.to_numeric(df["manifest_id"], errors="coerce")
    df = df.dropna(subset=["manifest_id"])
    df["manifest_id"] = df["manifest_id"].astype(int)
    for c in _COLS.values():
        if c not in df.columns:
            df[c] = None
    df["reviewed_on"] = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    df["workbook"] = path.name
    return df.reset_index(drop=True)


def _text(v: Any) -> str | None:
    return None if _blank(v) else re.sub(r"\s+", " ", str(v)).strip()


def _misreads(r: pd.Series) -> dict[str, bool]:
    """Which fields the model read wrong (only 'Photo read wrong' with a correction filled)."""
    if r["verdict"] != PHOTO_WRONG:
        return {"lr_misread": False, "amount_misread": False, "name_misread": False}
    c_lr, c_amt, c_name = _text(r["correct_lr_no"]), parse_amount(r["correct_amount"]), _text(r["correct_transporter"])
    p_amt = parse_amount(r["photo_amount"])
    return {"lr_misread": bool(c_lr) and lr_digits(c_lr) != lr_digits(r["photo_lr_no"] or ""),
            "amount_misread": c_amt is not None and (p_amt is None or abs(c_amt - p_amt) > 1),
            "name_misread": bool(c_name) and c_name.lower() != (_text(r["photo_transporter"]) or "").lower()}


class ReviewKnowledge:
    """What the reviews taught, rebuilt from v2_labels.csv on every run (so it never drifts)."""

    def __init__(self, labels: pd.DataFrame | None = None):
        self.labels = labels if labels is not None else pd.DataFrame()
        self.by_manifest: dict[int, dict] = {}
        self.name_map: dict[str, str] = {}
        self.aliases: set[tuple[str, str]] = set()
        if self.labels.empty:
            return
        from ..learn.memory import memory_key
        for r in self.labels.to_dict("records"):
            mid = int(r["manifest_id"])
            self.by_manifest[mid] = r
            photo, correct = _text(r.get("photo_transporter")), _text(r.get("correct_transporter"))
            if r["verdict"] == PHOTO_WRONG and photo and correct:
                self.name_map[photo.lower()] = correct
            if r["verdict"] == NOT_NEEDED and photo and _text(r.get("system_transporter")) \
                    and r.get("action") in ("Check transporter", "Review") \
                    and photo.lower() != str(r["system_transporter"]).strip().lower():
                self.aliases.add((memory_key(str(r["system_transporter"])), photo.lower()))

    # ---- used while reading -----------------------------------------------------
    def correction(self, manifest_id: Any) -> dict | None:
        """{lr_no, amount, transporter} from a 'Photo read wrong' review of this manifest."""
        r = self.by_manifest.get(_int(manifest_id))
        if not r or r["verdict"] != PHOTO_WRONG:
            return None
        out = {"lr_no": _text(r.get("correct_lr_no")), "amount": parse_amount(r.get("correct_amount")),
               "transporter": _text(r.get("correct_transporter"))}
        return out if any(v is not None for v in out.values()) else None

    def accepted(self, manifest_id: Any) -> str | None:
        """The Action a reviewer marked 'Flag not needed' for this manifest."""
        r = self.by_manifest.get(_int(manifest_id))
        return str(r["action"]) if r and r["verdict"] == NOT_NEEDED and not _blank(r.get("action")) else None

    def is_alias(self, system_name: Any, photo_name: str) -> bool:
        if not self.aliases or _blank(system_name):
            return False
        from ..learn.memory import memory_key
        return (memory_key(str(system_name)), photo_name.lower()) in self.aliases


_ACTION_FLAG = {"Check transporter": ("name_mismatch",), "Check LR number": ("lr_mismatch",),
                "Fill LR number": ("lr_mismatch",), "Check amount": ("amount_mismatch",),
                "Review": ("name_mismatch", "lr_mismatch", "amount_mismatch")}


def apply_to_flags(flags: pd.DataFrame, knowledge: ReviewKnowledge, names=None) -> pd.DataFrame:
    """Mismatch flags (history / Summary rows, one per manifest) after the ground team's verdicts,
    so a model misread the reviewers already corrected is not reported as a mismatch:

        Flag not needed  -> the flag of the reviewed Action is cleared
        Photo read wrong -> each field with a correction is compared again: corrected value vs system
        System wrong     -> kept: it was a real mismatch (fixed in the system afterwards)
    """
    if flags.empty or not knowledge.by_manifest:
        return flags
    from .ground import LR_MISMATCH, NAME_MISMATCH
    from .match import lr_check
    from .parse import score_lr
    if names is None:
        from .name_check import NameChecker
        names = NameChecker(reviews=knowledge)
    out = flags.copy()
    for col in ("name_mismatch", "lr_mismatch", "amount_mismatch"):
        if col in out.columns and out[col].dtype != bool:       # history read back as text
            out[col] = out[col].astype(str).str.lower().eq("true")
    mids =pd.to_numeric(out["manifest_id"], errors="coerce")
    for i in out.index[mids.isin(set(knowledge.by_manifest))]:
        r = knowledge.by_manifest[int(mids[i])]
        if r["verdict"] == NOT_NEEDED:
            for col in _ACTION_FLAG.get(str(r.get("action")), ()):
                out.at[i, col] = False
        elif r["verdict"] == PHOTO_WRONG:
            name, lr, amt = _text(r.get("correct_transporter")), _text(r.get("correct_lr_no")), \
                parse_amount(r.get("correct_amount"))
            if name:
                out.at[i, "name_mismatch"] = names.check(name, r.get("system_transporter"))[0] in NAME_MISMATCH
            if lr:
                sys_lr = _text(r.get("system_lr_no")) or ""
                out.at[i, "lr_mismatch"] = "missing in system" in LR_MISMATCH if sys_lr.lower().startswith(
                    "not filled") else lr_check(score_lr(lr, sys_lr)) in LR_MISMATCH
            if amt is not None and "amount_mismatch" in out.columns:
                ref = parse_amount(r.get("system_lr_amount"))
                out.at[i, "amount_mismatch"] = ref is None or (abs(amt - ref) > 50 and abs(amt - ref) > 0.1 * ref)
    return out


def _int(v: Any) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def load(settings) -> ReviewKnowledge:
    path = settings.path("paths.feedback_dir") / LABELS_FILE
    if not path.exists():
        return ReviewKnowledge()
    return ReviewKnowledge(pd.read_csv(path, dtype=object, keep_default_na=False).replace("", None))


def learn(settings, folders: list[Path] | None = None) -> tuple[ReviewKnowledge, dict]:
    """Pick up new / changed reviewed workbooks, update the labels, rebuild the knowledge + report."""
    fb_dir = settings.path("paths.feedback_dir")
    out_dir = settings.path("paths.output_dir")
    fb_dir.mkdir(parents=True, exist_ok=True)
    folders = folders or [fb_dir, out_dir]
    ledger_path = fb_dir / LEDGER_FILE
    done = set(ledger_path.read_text(encoding="utf-8").split()) if ledger_path.exists() else set()

    books = sorted({p for f in folders if Path(f).exists() for p in Path(f).glob("*.xlsx") if is_v2_review(p)},
                   key=lambda p: p.stat().st_mtime)
    new_rows, learned, seen = [], [], []
    for p in books:
        h = _sha1(p)
        if h in done:
            continue
        try:
            rows = parse_review(p)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read review %s: %s", p.name, exc)
            continue
        seen.append(h)
        if len(rows):
            new_rows.append(rows)
            learned.append(f"{p.name} ({len(rows)} rows)")

    labels_path = fb_dir / LABELS_FILE
    labels = pd.read_csv(labels_path, dtype=object, keep_default_na=False).replace("", None) \
        if labels_path.exists() else pd.DataFrame()
    if new_rows:
        new = pd.concat(new_rows, ignore_index=True)
        new = pd.concat([new, pd.DataFrame([_misreads(r) for _, r in new.iterrows()])], axis=1)
        if not labels.empty:
            labels = labels[~pd.to_numeric(labels["manifest_id"]).astype(int).isin(set(new["manifest_id"]))]
        labels = pd.concat([labels, new], ignore_index=True).drop_duplicates("manifest_id", keep="last")
        labels.to_csv(labels_path, index=False, encoding="utf-8-sig")
        labels = pd.read_csv(labels_path, dtype=object, keep_default_na=False).replace("", None)
    if seen:                                                   # unchanged files are not read again
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write("".join(h + "\n" for h in seen))
    knowledge = ReviewKnowledge(labels)
    if new_rows and not labels.empty:
        write_report(labels, out_dir / REPORT_FILE)
    summary = {"workbooks": learned, "labels_total": len(labels), "photo_names": len(knowledge.name_map),
               "aliases": len(knowledge.aliases),
               "corrections": sum(1 for m in knowledge.by_manifest if knowledge.correction(m))}
    if learned:
        log.info("v2 reviews learned: %s", summary)
    return knowledge, summary


def _flags(labels: pd.DataFrame) -> pd.DataFrame:
    d = labels.copy()
    for c in ("lr_misread", "amount_misread", "name_misread"):
        d[c] = d[c].astype(str).str.lower() == "true"
    return d


def _block(g: pd.DataFrame) -> dict:
    return {"Reviewed LRs": len(g), SYSTEM_WRONG: int((g["verdict"] == SYSTEM_WRONG).sum()),
            PHOTO_WRONG: int((g["verdict"] == PHOTO_WRONG).sum()), NOT_NEEDED: int((g["verdict"] == NOT_NEEDED).sum()),
            "LR no misread": int(g["lr_misread"].sum()), "Amount misread": int(g["amount_misread"].sum()),
            "Transporter misread": int(g["name_misread"].sum())}


def write_report(labels: pd.DataFrame, path: Path) -> Path:
    d = _flags(labels)
    n = len(d)
    fields = pd.DataFrame([
        {"Field": f, "Reviewed LRs": n, "Model misread": int(d[c].sum()),
         "Model right %": round((1 - d[c].sum() / n) * 100, 1) if n else None}
        for f, c in (("LR number", "lr_misread"), ("Amount", "amount_misread"), ("Transporter", "name_misread"))])
    by = lambda key: pd.DataFrame([{key: k, **_block(g)} for k, g in d.groupby(d[key].fillna("-"))] +  # noqa: E731
                                  [{key: "All", **_block(d)}])
    mis = d[d["verdict"] == PHOTO_WRONG][["reviewed_on", "workbook", "manifest_id", "state", "fc",
                                         "system_transporter", "photo_lr_no", "correct_lr_no", "photo_amount",
                                         "correct_amount", "photo_transporter", "correct_transporter", "note"]]
    sheets = [("By field", fields), ("By transporter", by("system_transporter").rename(
        columns={"system_transporter": "Transporter (system)"})), ("By state", by("state").rename(
        columns={"state": "State"})), ("Misreads", mis)]
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as xl:
            for name, frame in sheets:
                frame.to_excel(xl, sheet_name=name, index=False)
                ws = xl.sheets[name]
                ws.freeze_panes = "B2"
                for cell in ws[1]:
                    ws.column_dimensions[cell.column_letter].width = min(max(len(str(cell.value)) + 2, 11), 30)
    except PermissionError:
        log.warning("%s is open - close it; it is rebuilt with the next review", path)
    return path
