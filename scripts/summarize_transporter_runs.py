"""Consolidate every v1 transporter-check run into one summary workbook.

Question answered: which transporters appear on the LR photo but are NOT the
transporter recorded in the system - how many unique ones, per state.

Inputs : data/output/lr_verification_*.csv and data/output/drive_runs/*.csv
         data/feedback/labels_master.csv (human review verdicts)
Output : data/output/Transporter_photo_vs_system_<date>.xlsx

Usage  : .venv/Scripts/python scripts/summarize_transporter_runs.py
"""
from __future__ import annotations

import glob
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "output"

# Text the OCR picks up from the LR form, the consignee / AgroStar side, or
# private-vehicle slips - none of it is a transporter name.
JUNK = re.compile(
    r"\b(agro ?star|u\.? ?link|ulink|agritec|krishi|kendra|beej|bhandar|seva|"
    r"agri junction|one stop|traders?|enterprises? store|part ?load|pvt vehicle|"
    r"private|transport id|transporter name|service tax|gst|goods receipt|"
    r"consignment|consignor|consignee|condition of|delivered|receiv|"
    r"acknowledg|invoice|order|dealer|control of|freight paid|to pay|"
    r"dld|vertual|virtual|lr not|insurance|owner'?s risk|note)\b",
    re.I,
)
# Words that need to be present for a short / odd read to count as a name.
TRANSPORT_WORD = re.compile(
    r"(transport|roadline|roadway|road line|road way|carrier|cargo|logistic|"
    r"parcel|express|movers|freight|phret|kariyar|keriyar|kairiyar|goods|"
    r"travels|corporation|agency|services?|tpt)",
    re.I,
)
GENERIC = {
    "M", "S", "MS", "M/S", "THE", "PVT", "LTD", "LIMITED", "PRIVATE", "CO", "COMPANY",
    "B2B", "ROUTE", "NO", "AND", "LLP", "INDIA",
}
SPELL = [
    (r"\bS(H)?R(E)?E\b|\bSRI\b|\bSHRI\b", "SHRI"),
    (r"ROAD ?LINES?", "ROADLINES"),
    (r"ROAD ?WAYS?", "ROADWAYS"),
    (r"CARRIERS", "CARRIER"),
    (r"LOGISTICS|LOGISTC|LOGSTIC", "LOGISTIC"),
    (r"COM\w*PANY|COMPONY|COPANY|COIPANY", "COMPANY"),
    (r"TRANSPORTS?", "TRANSPORT"),
    (r"FRIEGHT", "FREIGHT"),
    (r"DAIIY", "DAILY"),
]


def clean(name: str, ocr: bool = True) -> str:
    s = str(name or "").upper()
    s = re.sub(r"\(.*?\)|\bB2B\b|\bROUTE\b.*$", " ", s)
    s = re.sub(r"[^A-Z ]+", " ", s)
    for pat, rep in SPELL:
        s = re.sub(pat, rep, s)
    words = [w for w in s.split() if w not in GENERIC]
    # OCR noise in front of the name, e.g. "DLN BATHINA ..." / "0IL BATHINA ..."
    while ocr and len(words) > 2 and len(words[0]) <= 3 and words[0] not in {"SHRI", "NEW", "MAA", "JAY", "SKT", "RAJ"}:
        words = words[1:]
    return " ".join(words).strip()


def core(name: str) -> str:
    """Name without the 'transport'-type words, for comparing two names."""
    return " ".join(
        w for w in clean(name).split()
        if not TRANSPORT_WORD.fullmatch(w.lower()) and w not in {"SHRI", "NEW"}
    ) or clean(name)


def is_name(raw: str, cleaned: str) -> bool:
    if not cleaned or JUNK.search(str(raw)) or JUNK.search(cleaned):
        return False
    letters = cleaned.replace(" ", "")
    if len(letters) < 4:
        return False
    if TRANSPORT_WORD.search(cleaned):
        return True
    # a bare word (e.g. 'KHATU', 'SAIKRUPA', 'DTR') counts only if seen often enough;
    # decided later from frequency
    return True


def same(a: str, b: str) -> bool:
    ca, cb = core(a), core(b)
    if not ca or not cb:
        return False
    if fuzz.ratio(ca, cb) >= 85:
        return True
    short, long_ = sorted((ca.replace(" ", ""), cb.replace(" ", "")), key=len)
    return len(short) >= 5 and short in long_


def photo_name(row) -> tuple[str, str]:
    """Best transporter name for the photo + where it came from."""
    reason = str(row.get("learned_reason") or "")
    m = re.search(r"belongs to (.+?) \(seen", reason)
    if m:
        return m.group(1), "phone number on LR (learned)"
    second = str(row.get("second_opinion") or "")
    m = re.search(r"qwen_vl read '(.+?)' -> \w+ [\d.]+ \(used", second)
    if m:
        return m.group(1), "Qwen re-read"
    latin = row.get("lr_transporter_name_latin")
    if isinstance(latin, str) and latin.strip():
        return latin, "OCR"
    return str(row.get("lr_transporter_name") or ""), "OCR"


def main() -> int:
    files = sorted(glob.glob(str(OUT / "lr_verification_*.csv"))) + sorted(
        glob.glob(str(OUT / "drive_runs" / "lr_verification_*.csv"))
    )
    runs = []
    for f in files:
        d = pd.read_csv(f, dtype=str)
        d["run"] = re.search(r"(\d{8}_\d{6})", f).group(1)
        runs.append(d)
    allrows = pd.concat(runs, ignore_index=True)
    run_list = (
        allrows.groupby("run").agg(packages=("package_code", "size"),
                                   MATCH=("verdict", lambda v: (v == "MATCH").sum()),
                                   MISMATCH=("verdict", lambda v: (v == "MISMATCH").sum()),
                                   REVIEW=("verdict", lambda v: (v == "REVIEW").sum()))
        .reset_index()
    )
    # one row per package: the latest run wins
    pk = allrows.sort_values("run").drop_duplicates("package_code", keep="last").copy()
    pk["system_clean"] = pk["transport_name"].map(lambda n: clean(n, ocr=False))

    labels = pd.read_csv(ROOT / "data" / "feedback" / "labels_master.csv", dtype=str)
    labels = labels.drop_duplicates("package_code", keep="last").set_index("package_code")
    pk["human_verdict"] = pk["package_code"].map(labels["human_verdict"])

    names = pk.apply(photo_name, axis=1, result_type="expand")
    pk["photo_raw"], pk["photo_source"] = names[0], names[1]
    pk["photo_clean"] = pk["photo_raw"].map(clean)

    # different transporter on the photo: human said Not Match, or model said
    # MISMATCH and no human said Match / private vehicle / not an LR
    human = pk["human_verdict"].fillna("")
    diff = (human == "Not Match") | ((pk["verdict"] == "MISMATCH") & (human == ""))
    cand = pk[diff].copy()
    cand["confirmed_by"] = cand["human_verdict"].map(lambda v: "Human review" if v == "Not Match" else "Model only")
    cand = cand[[is_name(r, c) for r, c in zip(cand["photo_raw"], cand["photo_clean"])]]
    # the photo name is really the system name (OCR spelling) -> not a different transporter
    cand = cand[[not same(p, s) for p, s in zip(cand["photo_clean"], cand["system_clean"])]]

    # group spelling variants: most frequent spelling becomes the canonical name
    freq = cand["photo_clean"].value_counts()
    canon: dict[str, str] = {}
    heads: list[str] = []
    for n in freq.index:
        for h in heads:
            if same(n, h):
                canon[n] = h
                break
        else:
            heads.append(n)
            canon[n] = n
    cand["photo_transporter"] = cand["photo_clean"].map(canon)
    counts = cand["photo_transporter"].value_counts()
    # bare words without a transport word that show up once are OCR noise
    keep = {
        n for n, c in counts.items()
        if TRANSPORT_WORD.search(n) or (c >= 2 and len(n.replace(" ", "")) >= 5) or len(n.split()) >= 2
    }
    cand = cand[cand["photo_transporter"].isin(keep)]
    cand["photo_transporter"] = cand["photo_transporter"].str.title()

    # hand-checked names: config/photo_transporter_names.csv (blank final_name = not a transporter)
    names_csv = ROOT / "config" / "photo_transporter_names.csv"
    if names_csv.exists():
        fixed = pd.read_csv(names_csv, dtype=str, keep_default_na=False)
        fixed = dict(zip(fixed["auto_name"].str.strip(), fixed["final_name"].str.strip()))
        unchecked = sorted(set(cand["photo_transporter"]) - set(fixed))
        if unchecked:
            print(f"{len(unchecked)} names not in {names_csv.name} (kept as read): {unchecked}")
        cand["photo_transporter"] = cand["photo_transporter"].map(lambda n: fixed.get(n, n))
        cand = cand[cand["photo_transporter"] != ""]
        cand = cand[[not same(p, s) for p, s in zip(cand["photo_transporter"], cand["system_clean"])]]

    system_names = pk["system_clean"].dropna().unique().tolist()

    def in_system(n: str) -> str:
        hit = next((s for s in system_names if same(n, s)), None)
        return "Yes" if hit else "No"

    tr = (
        cand.groupby("photo_transporter")
        .agg(states=("state", lambda s: ", ".join(sorted(s.dropna().unique()))),
             packages=("package_code", "size"),
             human_confirmed=("confirmed_by", lambda s: (s == "Human review").sum()),
             system_names_instead=("transport_name", lambda s: "; ".join(s.value_counts().index[:4])),
             spellings_seen=("photo_raw", lambda s: "; ".join(s.str.strip().value_counts().index[:5])),
             example_photo=("lr_image_link", "first"))
        .reset_index()
        .sort_values("packages", ascending=False)
    )
    tr.insert(1, "In system transporter list?", tr["photo_transporter"].map(in_system))
    tr = tr.rename(columns={"photo_transporter": "Transporter on LR photo"})
    new_names = set(tr.loc[tr["In system transporter list?"] == "No", "Transporter on LR photo"])

    state = (
        cand.groupby("state")
        .agg(**{"Packages with other transporter on photo": ("package_code", "size"),
                "Unique transporters on photo (not system)": ("photo_transporter", "nunique"),
                "of which NOT in system list at all": ("photo_transporter", lambda s: s[s.isin(new_names)].nunique()),
                "Human confirmed packages": ("confirmed_by", lambda s: (s == "Human review").sum())})
        .reset_index()
    )
    tot = pk.groupby("state").size().rename("Packages checked")
    state = state.merge(tot, on="state", how="right").fillna(0)
    state = state[["state", "Packages checked"] + [c for c in state.columns if c not in ("state", "Packages checked")]]
    state = state.sort_values("Unique transporters on photo (not system)", ascending=False)
    num = state.columns[1:]
    state[num] = state[num].astype(int)
    total = {"state": "ALL (unique overall)", "Packages checked": len(pk),
             "Packages with other transporter on photo": len(cand),
             "Unique transporters on photo (not system)": cand["photo_transporter"].nunique(),
             "of which NOT in system list at all": len(new_names),
             "Human confirmed packages": int((cand["confirmed_by"] == "Human review").sum())}
    state = pd.concat([state, pd.DataFrame([total])], ignore_index=True)

    by_state_list = (
        cand.groupby(["state", "photo_transporter"])
        .agg(packages=("package_code", "size"),
             system_transporter=("transport_name", lambda s: "; ".join(s.value_counts().index[:4])),
             fcs=("fc", lambda s: ", ".join(sorted(s.dropna().unique()))))
        .reset_index()
        .sort_values(["state", "packages"], ascending=[True, False])
    )
    by_state_list.insert(2, "In system transporter list?",
                         by_state_list["photo_transporter"].map(lambda n: "No" if n in new_names else "Yes"))

    detail = cand[["run", "state", "fc", "package_code", "manifest_id", "dispatch_on", "transport_name",
                   "photo_transporter", "photo_raw", "photo_source", "verdict", "human_verdict",
                   "confirmed_by", "lr_image_link"]]

    stamp = date.today().strftime("%Y%m%d")
    path = OUT / f"Transporter_photo_vs_system_{stamp}.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        state.to_excel(xw, sheet_name="By state", index=False)
        by_state_list.to_excel(xw, sheet_name="State x transporter", index=False)
        tr.to_excel(xw, sheet_name="Transporters", index=False)
        detail.to_excel(xw, sheet_name="Packages", index=False)
        run_list.to_excel(xw, sheet_name="Runs", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 60)
    print(state.to_string(index=False))
    print(f"\n{len(tr)} unique transporters -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
