"""State-wise review workbook: Summary (states x remarks) + one sheet per state,
and `lr-verify learn` reads the reviews back from every state sheet."""
import pandas as pd
from openpyxl import load_workbook

from lr_verify.learn.feedback import parse_feedback_workbook
from lr_verify.pipeline import REMARKS, VerificationPipeline


def _report() -> pd.DataFrame:
    rows = [
        ("P1", "Maharashtra", "MATCH"), ("P2", "Maharashtra", "MISMATCH"), ("P3", "Maharashtra", "REVIEW"),
        ("P4", "Gujarat", "MATCH"), ("P5", "Gujarat", "NOT_AN_LR"), ("P6", None, "MATCH"),
    ]
    df = pd.DataFrame([{"package_code": p, "manifest_id": i, "fc": "FC1", "state": s,
                        "transport_name": "Sai Krupa Transport", "verdict": v, "match_score": 90.0}
                       for i, (p, s, v) in enumerate(rows)])
    df["remarks"] = df["verdict"].map(REMARKS)
    return df


def test_workbook_has_summary_and_state_sheets(tmp_path):
    path = VerificationPipeline.write_excel(_report(), tmp_path / "r.xlsx")
    assert load_workbook(path).sheetnames == ["Summary", "Maharashtra", "Gujarat", "Unknown"]

    summary = pd.read_excel(path, sheet_name="Summary").set_index("State")
    assert list(summary.columns[:3]) == ["Matched", "Not Matched", "Need Human Review"]
    assert summary.loc["Maharashtra", "Total"] == 3
    assert summary.loc["Gujarat", "Need Human Review - image is not an LR"] == 1
    assert summary.loc["Grand Total", "Matched"] == 3
    assert summary.loc["Grand Total", "Total"] == 6

    guj = pd.read_excel(path, sheet_name="Gujarat")
    assert set(guj["Package Code"]) == {"P4", "P5"}
    assert "Human Verdict" in guj.columns


def test_learn_reads_every_state_sheet(tmp_path):
    path = VerificationPipeline.write_excel(_report(), tmp_path / "r.xlsx")
    fb = parse_feedback_workbook(path)
    # untouched Matched / Not Matched rows count as agreement; review rows are skipped
    assert sorted(f.package_code for f in fb) == ["P1", "P2", "P4", "P6"]
