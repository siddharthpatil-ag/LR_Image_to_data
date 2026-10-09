import pytest

from lr_verify.match.fuzzy import NameMatcher
from lr_verify.schemas import OCRLine

m = NameMatcher()


@pytest.mark.parametrize("system,ocr", [
    ("Nitin Road Lines -43978", "NITIN ROAD LINES"),
    ("OM TRANSPORT JBL-101756", "ॐ ट्रांसपोर्ट"),
    ("Isani Transport", "ઈસાણી ટ્રાન્સપોર્ટ કું."),
    ("Bhavnagar Road cargo", "BHAVNAGAR ROAD CARGO SERVICE"),
    ("SHRI SHUBHAM CARGO MOVERS-14625", "Subham Cargo Movers"),
    ("SHRI MAHAVEER ROAD LINES-5341", "Mahavir Roadlines"),
    ("B2B-Meena Enterprises", "MEENA ENTERPRISES"),
    ("Grandhi Transport", "Transport Grandhi"),            # token order swapped
    ("SWAGATH", "SWAGATH TRANSPORT"),
    ("SHREE GURUNANAK TRANSPORT-460124", "Shri Guru Nanak Transport Co."),
])
def test_true_matches(system, ocr):
    assert m.verdict(m.score_pair(system, ocr).score) == "MATCH"


@pytest.mark.parametrize("system,ocr", [
    ("Shree Samartha Logistics", "SIDDHIVINAYAK TRANSPORT"),
    ("Shree Samartha Logistics", "सिद्धिविनायक ट्रान्सपोर्ट"),
    ("New Vijayajanaki Daily Parcel", "NSR DAILY PARCEL SERVICES"),
    ("KRANTHI ROAD TRANSPORT", "NSR DAILY PARCEL SERVICES"),
    ("Nitin Road Lines -43978", "ULINK AGRITECH PVT LTD"),
])
def test_true_mismatches(system, ocr):
    assert m.verdict(m.score_pair(system, ocr).score) == "MISMATCH"


def test_short_core_names_need_the_token_itself():
    # 'OM' must not match any string that merely shares letters
    assert m.score_pair("OM TRANSPORT", "SOMNATH ROADWAYS").score < 60
    # bare 'om' (also a religious header on bilties) only earns REVIEW ...
    assert 60 <= m.score_pair("OM TRANSPORT", "ॐ नमः शिवाय").score < 85
    assert 60 <= m.score_pair("OM TRANSPORT", "Om Roadlines").score < 85
    # ... unless the generic words line up too
    assert m.score_pair("OM TRANSPORT", "Om Transport Co.").score >= 85
    assert m.score_pair("OM TRANSPORT JBL-101756", "ॐ ट्रांसपोर्ट").score >= 85


def test_best_in_lines_joins_adjacent_boxes():
    lines = [OCRLine("Mob 9752033127", 0.9), OCRLine("NITIN ROAD", 0.9, 0, 10, 100, 40),
             OCRLine("LINES", 0.9, 0, 10, 100, 40), OCRLine("Consignor M/s ULink", 0.8)]
    res = m.match("Nitin Road Lines -43978", None, lines)
    assert res.verdict == "MATCH"
    assert "NITIN" in res.best_ocr_line


def test_match_edge_cases():
    assert m.match("", "X").verdict == "NO_SYSTEM_NAME"
    assert m.match("Some Transport", None, []).verdict == "NO_TEXT"
