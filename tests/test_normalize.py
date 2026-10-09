from lr_verify.match.normalize import (
    clean_system_name, core_name, detect_script, initials, normalize_name, skeleton,
    transliterate_to_latin,
)


def test_clean_system_name_strips_codes_and_prefixes():
    assert clean_system_name("Nitin Road Lines -43978") == "Nitin Road Lines"
    assert clean_system_name("OM TRANSPORT JBL-101756") == "OM TRANSPORT"
    assert clean_system_name("SHRI SHUBHAM CARGO MOVERS-14625") == "SHRI SHUBHAM CARGO MOVERS"
    assert clean_system_name("B2B-Meena Enterprises") == "Meena Enterprises"
    assert clean_system_name("  Shree Samartha Logistics ") == "Shree Samartha Logistics"
    assert clean_system_name(None) == ""


def test_normalize_phonetic_folding():
    assert normalize_name("Shubham") == normalize_name("Subham")
    assert normalize_name("Mahaveer") == normalize_name("Mahavir")
    assert normalize_name("Roadlines") == normalize_name("Road Lines").replace(" ", "")
    assert normalize_name("M/S Vali Transport") == "vali transport"
    assert normalize_name("Krishna") == normalize_name("Krushna").replace("u", "i")


def test_transliteration_of_indic_scripts():
    assert detect_script("ॐ ट्रांसपोर्ट") == "devanagari"
    assert detect_script("ઈસાણી ટ્રાન્સપોર્ટ") == "gujarati"
    assert normalize_name("ॐ ट्रांसपोर्ट").startswith("om ")
    assert core_name("ઈસાણી ટ્રાન્સપોર્ટ કું.") == "isani"
    assert "transaport" in normalize_name("सिद्धिविनायक ट्रान्सपोर्ट")
    assert transliterate_to_latin("plain latin") == "plain latin"


def test_core_name_drops_generic_words_but_never_everything():
    assert core_name("SHRI MAHAVEER ROAD LINES") == "mahavir"
    assert core_name("OM TRANSPORT") == "om"
    assert core_name("TRANSPORT") == "transport"
    assert core_name("Bhavnagar Road Cargo Service") == "bavnagar"


def test_skeleton_and_initials():
    assert skeleton("Siddhivinayak") == skeleton("Sidhivinayak")
    assert initials("New Vijayajanaki Daily Parcel") == "v"
    assert initials("Nagarjuna Sri Rama Daily Parcel") == "nr"
