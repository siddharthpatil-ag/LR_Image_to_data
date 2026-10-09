from lr_verify.extract.transporter import TransporterExtractor
from lr_verify.schemas import Extraction, OCRLine


def _ex(lines):
    return Extraction(engine="test", image_path="x.jpg", lines=lines, image_w=1280, image_h=900)


def test_address_line_with_transport_keyword_loses_to_signature_line():
    lines = [
        OCRLine("CI२९,  Transport Nagar Chandalbhata, Jabalpur", 0.62, 250, 169, 990, 223),  # big + keyword
        OCRLine("NIIIN IOAD LINIS", 0.22, 470, 107, 970, 188),                               # garbled letterhead
        OCRLine("For- Nitin Road Lines", 0.8, 960, 800, 1220, 820),
        OCRLine("No.", 0.8, 250, 248, 290, 274), OCRLine("Date", 0.7, 1100, 258, 1150, 284),
    ]
    ex = TransporterExtractor().apply(_ex(lines))
    assert ex.transporter_name == "Nitin Road Lines"


def test_glued_for_prefix_is_stripped_but_real_words_are_kept():
    clean = TransporterExtractor._clean
    assert clean("FOTBHAVNAGAR ROAD CARGO SERVICE") == "BHAVNAGAR ROAD CARGO SERVICE"
    assert clean("For,BHAVNAGAR ROAD CARGO SERVICE") == "BHAVNAGAR ROAD CARGO SERVICE"
    assert clean("FORWARDERS AND MOVERS") == "FORWARDERS AND MOVERS"


def test_invoice_and_consignee_rows_are_foreign():
    f = TransporterExtractor.is_foreign_line
    assert f("Transporter: Shree Samartha Logistics")
    assert f("Transporterः Shree Samartha Logistics")
    assert f("Consignee KISHAN AGRO CENTRE")
    assert f("ULINK AGRITECH PVT LTD")
    assert not f("SIDDHIVINAYAK TRANSPORT")


def test_invoice_transporter_label_never_becomes_candidate():
    lines = [OCRLine("Transporter: Shree Samartha Logistics", 0.9, 1000, 690, 1400, 710),
             OCRLine("For SIDDHIVINAYAK TRANSPORT", 0.9, 1100, 480, 1400, 500)]
    ex = TransporterExtractor().apply(_ex(lines))
    assert ex.transporter_name == "SIDDHIVINAYAK TRANSPORT"
    assert all("Samartha" not in c["text"] for c in ex.candidates)
