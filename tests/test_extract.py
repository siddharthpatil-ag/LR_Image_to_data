from lr_verify.extract.transporter import TransporterExtractor
from lr_verify.schemas import Extraction, OCRLine


def _ex(lines):
    return Extraction(engine="test", image_path="x.jpg", lines=lines, image_w=1280, image_h=900)


def test_letterhead_beats_consignor_and_noise():
    lines = [
        OCRLine("OPC : 8305543983", 0.9, 240, 90, 450, 110),
        OCRLine("Subject to jabalpur Jurisdiction", 0.8, 590, 90, 840, 110),
        OCRLine("NITIN ROAD LINES", 0.95, 470, 130, 970, 180),        # big, top, keyword
        OCRLine("C/29, Transport Nagar, Chandalbhata,Jabalpur", 0.8, 460, 185, 990, 205),
        OCRLine("Consignor M/s. U link", 0.7, 250, 300, 700, 330),
        OCRLine("Consignee M/S. Hari om Krishi", 0.7, 250, 350, 900, 380),
        OCRLine("COMPANY IS NOT RESPONSIBLE FOR LEAKAGE & BREAKAGE", 0.8, 230, 800, 720, 815),
        OCRLine("For- Nitin Road Lines", 0.8, 960, 800, 1220, 820),
    ]
    ex = TransporterExtractor().apply(_ex(lines))
    assert ex.transporter_name == "NITIN ROAD LINES"
    texts = [c["text"] for c in ex.candidates]
    assert "Nitin Road Lines" in texts or "NITIN ROAD LINES" in texts
    assert not any("Consign" in t for t in texts)


def test_for_signature_line_is_a_candidate():
    lines = [OCRLine("For SIDDHIVINAYAK TRANSPORT", 0.9, 1100, 480, 1400, 500)]
    ex = TransporterExtractor().apply(_ex(lines))
    assert ex.transporter_name == "SIDDHIVINAYAK TRANSPORT"


def test_generic_only_lines_are_ignored():
    lines = [OCRLine("TRANSPORT", 0.9, 0, 0, 100, 60), OCRLine("WAYBILLS", 0.9, 0, 100, 100, 120)]
    ex = TransporterExtractor().apply(_ex(lines))
    assert ex.transporter_name is None
