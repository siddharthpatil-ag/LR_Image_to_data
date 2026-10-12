"""B2B system-name clean-up, memory re-keying and the Qwen second-pass decision rules."""
import json
from pathlib import Path

import pytest

from lr_verify.config import Settings
from lr_verify.learn.memory import TransporterMemory, memory_key
from lr_verify.match.fuzzy import NameMatcher
from lr_verify.match.normalize import clean_system_name
from lr_verify.pipeline import VerificationPipeline
from lr_verify.schemas import Extraction, MatchResult, OCRLine


@pytest.mark.parametrize("system,clean", [
    ("B2B-Hindustan Roadlines Route 3", "Hindustan Roadlines"),
    ("B2B-Hindustan Roadlines Route No 1", "Hindustan Roadlines"),
    ("B2B-Mahadev Goods Carrier Route 6", "Mahadev Goods Carrier"),
    ("Shree Krishna Road Lines B2B loha mandi", "Shree Krishna Road Lines"),
    ("Ganesh Transport Loha Mandi B2B", "Ganesh Transport"),
    ("SAHAJ TRANSPORT B2B", "SAHAJ TRANSPORT"),
    ("Maa rewa Transport co.B2B", "Maa rewa Transport co"),
    ("TARANA GOLDEN B2B", "TARANA GOLDEN"),                       # no business word: kept whole
    ("B2B-Karwi-Banda Transport", "Karwi-Banda Transport"),
    ("Indore Basoda golden Transport B2B", "Indore Basoda golden Transport"),
    ("Nitin Road Lines -43978", "Nitin Road Lines"),             # non-B2B names unchanged
])
def test_b2b_names_are_cleaned(system, clean):
    assert clean_system_name(system) == clean


m = NameMatcher(thresholds={"match": 84.5, "review": 45})


@pytest.mark.parametrize("system,lr", [
    ("B2B-Hindustan Roadlines Route 3", "HINDUSTAN ROAD LINES"),
    ("B2B-Hindustan Roadlines Route No 1", "HINDUSTAN ROAD LINES"),
    ("B2B-Mahadev Goods Carrier Route 7", "MAHADEV GOODS CARRIER"),
    ("Sainath Transport B2B loha mandi", "Sainath Transport"),
])
def test_b2b_names_match_their_letterhead(system, lr):
    assert m.match(system, lr, [lr]).verdict == "MATCH"


@pytest.mark.parametrize("system,lr", [
    ("B2B-Hindustan Roadlines Route 3", "MAHADEV GOODS CARRIER"),
    ("Ganesh Transport Loha Mandi B2B", "Loha Mandi Transport"),
    ("B2B-Meena Enterprises", "KHATU SHYAM TRANSPORT"),
])
def test_b2b_names_still_reject_other_transporters(system, lr):
    assert m.match(system, lr, [lr]).verdict != "MATCH"


def test_memory_v1_keys_are_migrated(tmp_path: Path):
    v1 = {"version": 1,
          "transporters": {
              "sri krisna road lines b2b loha mandi": {
                  "display_name": "Shree Krishna Road Lines B2B loha mandi",
                  "system_names": ["Shree Krishna Road Lines B2B loha mandi"], "aliases": ["kriShN pAlan roD lAIns"],
                  "gstins": {}, "phones": {"8085600265": 2}, "tokens": {}, "confirmed": 2, "last_confirmed": "2026-10-09"}},
          "negatives": {"hindustan roadlines rote": {"mahadev guds karier": 1},
                        "hindustan roadlines rote no": {"purvancal logistik solution": 1}},
          "reviewed_images": {"a": {"verdict": "Match", "transporter": "sri krisna road lines b2b loha mandi"}}}
    path = tmp_path / "mem.json"
    path.write_text(json.dumps(v1), encoding="utf-8")
    mem = TransporterMemory(path)
    key = memory_key("Shree Krishna Road Lines B2B loha mandi")
    assert key in mem.transporters and mem.transporters[key]["phones"] == {"8085600265": 2}
    assert mem.alias_hit("Shree Krishna Road Lines B2B loha mandi", ["kriShN pAlan roD lAIns"])
    assert set(mem.data["negatives"]) == {memory_key("B2B-Hindustan Roadlines Route 3")}
    assert mem.data["reviewed_images"]["a"]["transporter"] == key
    mem.save()
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 2


# ---- second pass -------------------------------------------------------------------
def _pipeline(tmp_path: Path) -> VerificationPipeline:
    raw = {"paths": {k: f"data/{k}" for k in ("raw_dir", "images_dir", "cache_dir", "output_dir",
                                                "models_dir", "feedback_dir", "knowledge_dir")} | {"logs_dir": "logs"},
           "matching": {"thresholds": {"match": 85, "review": 60}},
           "ocr": {"second_pass": {"engine": "off"}}}
    return VerificationPipeline(Settings(raw=raw, root=tmp_path))


def _ext(engine, name, conf=0.9):
    return Extraction(engine=engine, image_path="x.jpg", lines=[OCRLine(text=name, confidence=conf)] if name else [],
                      transporter_name=name, transporter_name_latin=name, confidence=conf, image_h=100)


def test_second_reader_match_wins(tmp_path):
    p = _pipeline(tmp_path)
    first = MatchResult("Meena Enterprises", "IIEENA", 66.0, "REVIEW")
    ext, res = p._combine(_ext("easyocr", "IIEENA"), first, _ext("qwen_vl", "MEENA ENTERPRISES"),
                          "B2B-Meena Enterprises", None)
    assert res.verdict == "MATCH" and ext.engine == "qwen_vl"
    assert "used" in res.details["second_pass"]


def test_unsure_second_reader_does_not_overrule_review(tmp_path):
    p = _pipeline(tmp_path)
    first = MatchResult("Khatushyam Transport", "DESTIN", 48.0, "REVIEW")
    ext, res = p._combine(_ext("easyocr", "DESTIN"), first, _ext("qwen_vl", "Patel Beej Bhandar", conf=0.5),
                          "B2B-Khatushyam Transport", None)
    assert res.verdict == "REVIEW" and ext.engine == "easyocr"
    assert "first read kept" in res.details["second_pass"]


def test_second_reader_error_keeps_first_result(tmp_path):
    p = _pipeline(tmp_path)
    first = MatchResult("X Transport", None, 50.0, "REVIEW")
    err = Extraction(engine="qwen_vl", image_path="x.jpg", error="CUDA out of memory")
    ext, res = p._combine(_ext("easyocr", "Y"), first, err, "X Transport", None)
    assert res.verdict == "REVIEW" and "failed" in res.details["second_pass"]


def test_second_pass_is_off_without_gpu_or_when_disabled(tmp_path, monkeypatch):
    assert _pipeline(tmp_path).second_engine is None
    monkeypatch.setenv("LR_SECOND_PASS", "off")
    raw = {"ocr": {"second_pass": {"engine": "qwen_vl"}}}
    assert VerificationPipeline._second_pass_engine(Settings(raw=raw, root=tmp_path)) is None


def test_second_reader_naming_the_consignor_does_not_overrule_review(tmp_path):
    p = _pipeline(tmp_path)
    for read in ("AgroStar", "Ulink Agritech Pvt Ltd"):
        first = MatchResult("KP Roadline", "KP", 70.0, "REVIEW")
        ext, res = p._combine(_ext("easyocr", "KP"), first, _ext("qwen_vl", read, conf=0.95),
                              "KP Roadline B2B", None)
        assert res.verdict == "REVIEW" and ext.engine == "easyocr"
