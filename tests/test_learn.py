from pathlib import Path

from lr_verify.learn.feedback import parse_free_text
from lr_verify.learn.memory import TransporterMemory, extract_gstins, extract_phones


def test_free_text_remarks_from_first_review_round():
    assert parse_free_text("Transporter name is match") == "Match"
    assert parse_free_text("It’s a match , its AHUJA ROAD LINES") == "Match"
    assert parse_free_text("This is not a match . Mis match LR uploaded by team ") == "Not Match"
    assert parse_free_text("Not Matched , yes the transportname is match but language is gugarati") == "Match"
    assert parse_free_text(" image is not an LR , this was private vehicle receipt") == "Private vehicle"
    assert parse_free_text("image doesn’t have name so not a model mistake") == "No name on LR"
    assert parse_free_text("Need Human Review") is None
    assert parse_free_text(None) is None


def test_gstin_and_phone_extraction_tolerates_ocr_noise():
    text = "GST No.: 24AAKPI9018C1ZZ\nGSTIN - Z३AFOPC1O39G1ZW\nGSTIN:10AABCU0395G2ZP (ULink)\nMob 9752033127, 88278 38086"
    assert "24AAKPI9018C1ZZ" in extract_gstins(text)
    assert all("AABCU0395" not in g for g in extract_gstins(text))      # consignor PAN ignored
    assert extract_phones(text) == ["9752033127", "8827838086"]


def test_memory_learns_and_recognises(tmp_path: Path):
    mem = TransporterMemory(tmp_path / "mem.json")
    ocr = "ઈસાણી ટ્રાન્સપોર્ટ કું.\nTransport ID : 24AAKPI9018C1ZZ\nમો. 9909048163"
    mem.learn_match("Isani Transport", ocr, ["Transport ID"], correct_name="Isani Transport Co", image_id="img1")
    mem.learn_match("Santoshi Transport", "GSTIN 24AELFS3755D1ZZ", ["santoShi Logistics"], image_id="img2")
    mem.learn_mismatch("ALL BIHAR EXPRESS CARGO MOVERS", ["ALLIED CARRYING CORPORATION"], image_id="img3")
    mem.save()

    mem2 = TransporterMemory(tmp_path / "mem.json")
    owner = mem2.fingerprint_owner("Some unreadable letterhead\nGST 24AAKPI9018C1ZZ")
    assert owner is not None and owner[0] == "isani transport" and owner[1] == "gstin" and owner[3] == 1
    assert mem2.alias_hit("Santoshi Transport", ["SANTOSHI LOGISTICS", "Consignor ULink"]) is not None
    assert mem2.is_negative("All Bihar Express Cargo Movers", "Allied Carrying Corp")
    assert not mem2.is_negative("All Bihar Express Cargo Movers", "All Bihar Express")
    assert mem2.stats()["transporters"] == 2 and mem2.stats()["reviewed_images"] == 3
