"""Score a verification report against hand labels.

    python -m lr_verify.evaluate data/output/lr_verification_x.csv tests/fixtures/labels.csv

labels.csv columns: manifest_id, true_transporter_on_lr, expected_verdict[, script, note]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from .match.fuzzy import NameMatcher


def evaluate(report_path: str | Path, labels_path: str | Path) -> pd.DataFrame:
    rep = pd.read_csv(report_path)
    lab = pd.read_csv(labels_path)
    rep["manifest_id"] = pd.to_numeric(rep["manifest_id"], errors="coerce").astype("Int64")
    lab["manifest_id"] = pd.to_numeric(lab["manifest_id"], errors="coerce").astype("Int64")
    df = lab.merge(rep.drop_duplicates("manifest_id"), on="manifest_id", how="left", suffixes=("", "_rep"))

    m = NameMatcher()
    # did the engine read the right name? (independent of the system name)
    df["name_read_ok"] = [
        (not isinstance(t, str) or not t) or (bool(isinstance(r, str) and r) and m.score_pair(t, r).score >= 85)
        for t, r in zip(df["true_transporter_on_lr"], df["lr_transporter_name_latin"].fillna(df["lr_transporter_name"]))
    ]
    df["verdict_ok"] = df["verdict"] == df["expected_verdict"]
    # anything that is not a MATCH goes to a human, so REVIEW / NOT_AN_LR / MISMATCH are
    # interchangeable from the ops point of view; a false MATCH is the costly error.
    non_match = {"MISMATCH", "REVIEW", "NOT_AN_LR", "NO_TEXT"}
    df["verdict_acceptable"] = df["verdict_ok"] | (df["expected_verdict"].isin(non_match) & df["verdict"].isin(non_match))
    df["false_match"] = (df["verdict"] == "MATCH") & (df["expected_verdict"] != "MATCH")
    df["missed_match"] = (df["verdict"] != "MATCH") & (df["expected_verdict"] == "MATCH")

    cols = ["manifest_id", "script", "true_transporter_on_lr", "lr_transporter_name", "lr_transporter_name_latin",
            "transport_name", "match_score", "expected_verdict", "verdict", "name_read_ok", "verdict_ok", "engine"]
    out = df[[c for c in cols if c in df.columns]]
    n = len(out)
    print(out.to_string(index=False))
    print("\nrows:", n,
          "| name read correctly:", int(df["name_read_ok"].sum()), f"({df['name_read_ok'].mean():.0%})",
          "| verdict exact:", int(df["verdict_ok"].sum()), f"({df['verdict_ok'].mean():.0%})",
          "| verdict acceptable:", int(df["verdict_acceptable"].sum()), f"({df['verdict_acceptable'].mean():.0%})",
          "| false MATCH:", int(df["false_match"].sum()), "| missed MATCH:", int(df["missed_match"].sum()))
    by_script = df.groupby("script")[["name_read_ok", "verdict_acceptable"]].mean().round(2)
    print("\nby script:\n", by_script.to_string())
    return out


if __name__ == "__main__":  # pragma: no cover
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    evaluate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "tests/fixtures/labels.csv")
