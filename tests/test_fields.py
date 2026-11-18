from datetime import date

import pandas as pd

from lr_verify.fields.parse import (clean_reading, is_degenerate, lr_digits, norm_lr, parse_amount,
                                    parse_date, parse_json_answer, score_amount, score_lr)


def test_amounts_as_written_on_lrs():
    assert parse_amount("1,250/-") == 1250.0
    assert parse_amount("Rs. 1250.00") == 1250.0
    assert parse_amount("250=00") == 250.0
    assert parse_amount("740 00") == 740.0 and parse_amount("1,250 50") == 1250.5   # Rs | P columns
    assert parse_amount("1 250") == 1250.0                                          # spaced thousands
    assert parse_amount("₹ 1,25,000") == 125000.0
    assert parse_amount("१२५०") == 1250.0            # Devanagari digits
    assert parse_amount("૩૫૦/-") == 350.0             # Gujarati digits
    assert parse_amount(480) == 480.0
    assert parse_amount(None) is None and parse_amount("") is None and parse_amount("nil") is None


def test_lr_numbers():
    assert norm_lr(" gr no. 0123/A ") == "GRNO0123A"
    assert lr_digits("Nitin Road Lines -43978") == "43978"
    assert lr_digits("००४५६") == "456"
    assert score_lr(norm_lr("16868"), "16868") == "exact"
    assert score_lr(norm_lr("LR-016868"), "16868") == "digits"
    assert score_lr(norm_lr("16858"), "16868") == "close"
    assert score_lr(norm_lr("99"), "16868") == "wrong"
    assert score_lr(None, "16868") == "not_read"
    assert score_lr("123", None) == "no_system"
    assert score_lr("123", "Maharaj Transport") == "no_system"
    assert score_lr(norm_lr("5802"), "GNT/5802") == "digits"
    assert score_lr("95445-3", "BLY95445-3") == "digits"
    # ground team enters only the last 4 / 2 digits (2026-11-18)
    assert score_lr("6164287", "4287") == "short"
    assert score_lr("6165242", "Devnarayan 42") == "short"
    assert score_lr("6164288", "4287") == "short_close"
    assert score_lr("6164287", "1234") == "wrong"
    assert score_lr("6164287", "88") == "wrong"
    assert score_lr("287", "6164287") == "wrong"


def test_dates():
    assert parse_date("12/10/26") == date(2026, 10, 12)
    assert parse_date("12 - 10 - 2026") == date(2026, 10, 12)
    assert parse_date("१२/१०/२०२६") == date(2026, 10, 12)
    assert parse_date("yesterday") is None


def test_model_answers():
    assert is_degenerate("!!!!!!!!!!") and is_degenerate("  ") and not is_degenerate('{"a": 1}')
    assert parse_json_answer('```json\n{"lr_number": "123"}\n```') == {"lr_number": "123"}
    cut = parse_json_answer('{"lr_number": "4521", "total_amount": "1,200/-", "boxes": "1')
    assert cut["lr_number"] == "4521" and cut["total_amount"] == "1,200/-" and cut["_salvaged"]


def test_clean_reading_and_amount_scoring():
    rd = clean_reading({"lr_number": "4521", "freight": "1,100", "other_charges": "100",
                        "total_amount": "1200/-", "boxes": "6", "lr_date": "05/10/26"})
    assert rd["lr_amount"] == 1200.0 and rd["sum_check"] is True and rd["boxes"] == 6
    assert score_amount(rd, 1200) == "equal"
    assert score_amount(rd, 1100) == "in_lr"           # system = freight only, LR total adds hamali
    assert score_amount(rd, 900) == "differs"
    assert score_amount(rd, None) == "no_system" and score_amount(rd, float("nan")) == "no_system"
    only_freight = clean_reading({"freight": "350"})
    assert only_freight["lr_amount"] == 350.0 and only_freight["sum_check"] is None
    assert score_amount(clean_reading({}), 350) == "not_read"


def test_report_and_summary(tmp_path):
    from lr_verify.config import Settings
    from lr_verify.fields.runner import FieldsRun

    settings = Settings(raw={"paths": {"cache_dir": str(tmp_path), "output_dir": str(tmp_path)}})
    run = FieldsRun(settings, ["m1"])
    df = pd.DataFrame([
        {"manifest_id": 1, "fc": "A", "lr_number": "4521", "freight_amount": 1200.0, "cn_amount": 1200.0,
         "dispatch_on": "2026-10-05", "image_path": "a.jpg"},
        {"manifest_id": 2, "fc": "B", "lr_number": "777", "freight_amount": 500.0, "cn_amount": None,
         "dispatch_on": "2026-10-05", "image_path": "b.jpg"},
    ])
    results = {"m1": {
        "a.jpg": {"data": {"lr_number": "4521", "total_amount": "1,200/-", "lr_date": "06/10/26"}, "seconds": 9.0},
        "b.jpg": {"data": None, "degenerate": True, "seconds": 20.0},
    }}
    report = run.build_report(df, results)
    assert list(report["m1 | LR check"]) == ["exact", "not_read"]
    assert report.loc[0, "m1 | Date gap (days)"] == 1
    assert "garbled" in report.loc[1, "m1 | Note"]
    s = run.summary(report).iloc[0]
    assert s["LR No exact %"] == 50.0 and s["Amount = CN %"] == 100.0 and s["Garbled answers ('!!!')"] == 1
    path = run.write(report, run.summary(report))
    assert path.exists() and pd.read_excel(path, sheet_name="Summary").shape[0] == 1


def test_summary_when_no_date_was_read(tmp_path):
    """Colab 2026-10-27: no date parsed on any photo -> object column -> abs() crashed."""
    from lr_verify.config import Settings
    from lr_verify.fields.runner import FieldsRun

    run = FieldsRun(Settings(raw={"paths": {"cache_dir": str(tmp_path)}}), ["m1"])
    df = pd.DataFrame([{"manifest_id": 1, "lr_number": "5", "dispatch_on": "2026-10-05", "image_path": "a.jpg"}])
    report = run.build_report(df, {"m1": {"a.jpg": {"data": {"lr_number": "5"}, "seconds": None}}})
    s = run.summary(report).iloc[0]
    assert s["Date read %"] == 0.0 and s["Date within 7 days %"] is None and s["Median s/photo"] is None


def test_orientation_picks_the_most_readable_angle():
    from lr_verify.fields.orient import Orienter

    assert Orienter.best({0: 36, 90: 83, 270: 475}) == 270      # Colab photo 2436771
    assert Orienter.best({0: 20, 90: 1, 270: 4}) == 0
    assert Orienter.best({0: 0, 90: 0, 270: 0}) == 0              # unreadable: leave as is
    assert Orienter.best({}) == 0


def test_fallback_and_confidence():
    from lr_verify.fields.parse import merge_readings, needs_fallback

    main = clean_reading({"lr_number": "1161", "total_amount": "245", "freight": "195", "other_charges": "50"})
    assert not needs_fallback(main)
    assert needs_fallback(clean_reading({"lr_number": "1161"}))                 # amount missing
    assert not needs_fallback(clean_reading({"is_lorry_receipt": False}))       # not an LR: no second read
    f = merge_readings(main, clean_reading({"lr_number": "LR 1161", "total_amount": "245"}), "8b", "4b")
    assert f["lr_confidence"] == "agreed" and f["amount_confidence"] == "sum checked" and f["lr_source"] == "8b"
    empty = clean_reading({"lr_number": None, "total_amount": "300"})
    f = merge_readings(empty, clean_reading({"lr_number": "4549", "total_amount": "300"}), "8b", "4b")
    assert f["lr_number"] == "4549" and f["lr_source"] == "4b" and f["lr_confidence"] == "single read"
    assert f["amount_confidence"] == "agreed"
    f = merge_readings(clean_reading({}), None)
    assert f["lr_confidence"] == "not read" and f["amount_confidence"] == "not read"


def test_low_confidence_fallback_and_disagree():
    from lr_verify.fields.parse import merge_readings, needs_fallback

    unsure = clean_reading({"lr_number": "5426", "total_amount": "540", "confidence": 0.3})
    assert needs_fallback(unsure, 0.95) and not needs_fallback(unsure)          # threshold off = old rule
    assert not needs_fallback(clean_reading({"lr_number": "5426", "total_amount": "540",
                                             "confidence": 0.95}), 0.95)
    f = merge_readings(unsure, clean_reading({"lr_number": "1161", "total_amount": "1080"}), "8b", "4b")
    assert f["lr_number"] == "5426" and f["lr_source"] == "8b"                  # main value kept
    assert f["lr_confidence"] == "disagree" and f["amount_confidence"] == "disagree"


def test_final_columns_in_report(tmp_path):
    from lr_verify.config import Settings
    from lr_verify.fields.runner import FieldsRun

    settings = Settings(raw={"paths": {"cache_dir": str(tmp_path)}, "fields": {"fallback_model": "fb"}})
    run = FieldsRun(settings, ["main"])
    assert run.fallback == "fb" and FieldsRun(settings, ["main", "x"]).fallback is None
    df = pd.DataFrame([{"manifest_id": 1, "lr_number": "4549", "cn_amount": 4080.0, "image_path": "a.jpg"},
                       {"manifest_id": 2, "lr_number": "77", "cn_amount": 50.0, "image_path": "b.jpg"}])
    results = {"main": {"a.jpg": {"data": {"lr_number": None, "total_amount": "4080"}, "seconds": 20.0},
                        "b.jpg": {"data": {"lr_number": "77", "total_amount": "50"}, "seconds": 20.0}},
               "fb": {"a.jpg": {"data": {"lr_number": "4549", "total_amount": "4080"}, "seconds": 18.0}}}
    report = run.build_report(df, results)
    assert list(report["Final | LR check"]) == ["exact", "exact"]
    assert list(report["Final | LR No from"]) == ["fb", "main"]
    assert list(report["Final | Second reader used"]) == ["yes", "no"]
    assert report.loc[0, "Final | Seconds"] == 38.0
    summary = run.summary(report)
    assert summary["Model"].tolist() == ["main", "fb (fallback rows only)", "Final (main + fb fallback)"]
    assert summary.iloc[2]["LR No exact %"] == 100.0 and summary.iloc[0]["LR No exact %"] == 50.0



def test_model_store_drive_then_local(tmp_path, monkeypatch):
    from lr_verify.config import Settings
    from lr_verify.fields import store
    from lr_verify.fields.reader import FieldReader

    calls = []

    def fake_download(repo, target):
        calls.append(("download", repo))
        target.mkdir(parents=True)
        (target / "model.safetensors").write_text("w")

    def fake_quantise(source, target):
        calls.append(("quantise", source.name))
        target.mkdir(parents=True)
        (target / "model.safetensors").write_text("w4")

    monkeypatch.setattr(store, "_download", fake_download)
    monkeypatch.setattr(store, "_quantise", fake_quantise)
    drive, local = tmp_path / "drive_models", tmp_path / "local"
    settings = Settings(raw={"paths": {"models_dir": str(drive)}, "fields": {"models": {
        "big": {"repo": "Qwen/Qwen3-VL-8B-Instruct", "quant": "nf4"},
        "small": {"repo": "Qwen/Qwen3-VL-4B-Instruct", "quant": "fp16"}}}})

    assert store.ensure_local(settings, "big", local).name == "Qwen3-VL-8B-Instruct-nf4"
    assert store.ensure_local(settings, "small", local).name == "Qwen3-VL-4B-Instruct"
    assert (drive / "Qwen3-VL-8B-Instruct-nf4" / ".complete").exists()
    assert (drive / "Qwen3-VL-4B-Instruct" / "model.safetensors").read_text() == "w"
    assert not (local / "_download" / "Qwen3-VL-8B-Instruct").exists()          # scratch removed
    assert calls == [("download", "Qwen/Qwen3-VL-8B-Instruct"), ("quantise", "Qwen3-VL-8B-Instruct"),
                     ("download", "Qwen/Qwen3-VL-4B-Instruct")]

    # next session: new local disk, Drive copy reused -> no download
    calls.clear()
    store.ensure_local(settings, "big", tmp_path / "local2")
    assert calls == []

    # a Drive copy cut off halfway (no .complete) is rebuilt
    (drive / "Qwen3-VL-4B-Instruct" / ".complete").unlink()
    store.build_store(settings, "small", tmp_path / "scratch")
    assert calls == [("download", "Qwen/Qwen3-VL-4B-Instruct")]

    monkeypatch.setenv("LR_MODELS_DIR", str(local))
    path, pre = FieldReader(settings, "big").weights_path()
    assert path.endswith("Qwen3-VL-8B-Instruct-nf4") and pre
    path, pre = FieldReader(settings, "small").weights_path()
    assert path.endswith("Qwen3-VL-4B-Instruct") and not pre
    monkeypatch.setenv("LR_MODELS_DIR", str(tmp_path / "empty"))
    assert FieldReader(settings, "big").weights_path() == ("Qwen/Qwen3-VL-8B-Instruct", False)


def test_lr_groups_shared_photo_and_lr_number():
    from lr_verify.fields.match import assign_groups, group_totals

    full = pd.DataFrame([
        {"manifest_id": 1, "fc": "GNT01", "transport_name": "Sai Krupa", "lr_number": "5501",
         "dispatch_on": "2026-10-20", "lr_image_path": "a.jpg", "freight_amount": 540.0, "cn_amount": None},
        {"manifest_id": 2, "fc": "GNT01", "transport_name": "SAI KRUPA", "lr_number": "LR-5501",
         "dispatch_on": "2026-10-21", "lr_image_path": "b.jpg", "freight_amount": 540.0, "cn_amount": None},
        {"manifest_id": 3, "fc": "GNT01", "transport_name": "Sai Krupa", "lr_number": "5501",
         "dispatch_on": "2026-10-28", "lr_image_path": "c.jpg", "freight_amount": 100.0, "cn_amount": None},
        {"manifest_id": 4, "fc": "AKD02", "transport_name": "X", "lr_number": "X Roadlines",
         "dispatch_on": "2026-10-20", "lr_image_path": "a.jpg", "freight_amount": 60.0, "cn_amount": 60.0},
        {"manifest_id": 5, "fc": "AKD02", "transport_name": "X", "lr_number": "X Roadlines",
         "dispatch_on": "2026-10-20", "lr_image_path": "e.jpg", "freight_amount": 70.0, "cn_amount": None},
        {"manifest_id": 6, "fc": "AKD02", "transport_name": "X", "lr_number": "X Roadlines",
         "dispatch_on": "2026-10-20", "lr_image_path": "f.jpg", "freight_amount": 80.0, "cn_amount": None},
    ])
    g = assign_groups(full, read_lr={5: "LR 7781", 6: "7781"})
    assert list(g) == [1, 1, 3, 1, 5, 5]      # 1+2 same LR in 3 days, 4 same photo, 3 a week later, 5+6 read LR
    t = group_totals(full, g).set_index("manifest_id")
    assert t.loc[2, "group_manifests"] == 3 and t.loc[2, "group_freight"] == 1140.0
    assert t.loc[1, "group_cn"] == 60.0 and t.loc[3, "group_manifests"] == 1


def test_amount_check_and_action():
    from lr_verify.fields.match import action, amount_check

    assert amount_check(540, None, 540, None, 1, None, None) == ("match", 0.0)
    assert amount_check(1080, None, 540, 540, 2, 1080, None)[0] == "match (LR covers 2 manifests)"
    assert amount_check(640, 540, 540, None, 1, None, None) == ("freight matches, LR adds charges", 100.0)
    assert amount_check(870, 420, 430, None, 1, None, None, lr_other=430)[0].startswith("system amount is on")
    assert amount_check(24570, None, 245, 245, 1, None, None)[0] == "doubtful reading"      # 245.70
    assert amount_check(43875, None, 430, None, 1, None, None)[0] == "doubtful reading"     # tax invoice
    assert amount_check(24535, None, 70, None, 1, None, None, lr_number="24535")[0] == "not read"
    assert amount_check(0, 0, 80, 80, 1, None, None)[0] == "not read"
    assert amount_check(300, None, 150, None, 1, None, None)[0].startswith("LR higher (2x")
    assert amount_check(490, None, 790, 790, 1, None, None) == ("LR lower", -300.0)
    assert amount_check(500, None, None, None, 1, None, None)[0] == "no system amount"

    assert action("not an LR", "match", "match", 0, 100, []) == "Re-upload photo"
    assert action("ok", "different", "match", 0, 100, []) == "Check LR number"
    assert action("ok", "match", "LR lower", -300.0, 790, []) == "Check amount"
    assert action("ok", "match", "LR higher", 30.0, 400, []) == "Review"                    # small difference
    assert action("ok", "missing in system", "match", 0, 100, []) == "Fill LR number"
    assert action("ok", "match", "doubtful reading", 9e3, 100, []) == "Review"
    assert action("ok", "match", "match", 0, 100, ["agreed", "disagree"]) == "Review"
    assert action("ok", "match", "freight matches, LR adds charges", 100, 540, []) == "OK"


def test_checks_sheet_in_workbook(tmp_path):
    from lr_verify.config import Settings
    from lr_verify.fields.runner import FieldsRun

    settings = Settings(raw={"paths": {"cache_dir": str(tmp_path), "output_dir": str(tmp_path)},
                             "fields": {"fallback_model": "fb"}})
    run = FieldsRun(settings, ["main"])
    df = pd.DataFrame([{"manifest_id": 1, "fc": "RJ02", "lr_number": "4549", "freight_amount": 4080.0,
                        "cn_amount": 4080.0, "image_path": "a.jpg"},
                       {"manifest_id": 2, "fc": "RJ02", "lr_number": None, "freight_amount": 50.0,
                        "cn_amount": None, "image_path": "b.jpg"}])
    results = {"main": {"a.jpg": {"data": {"lr_number": "4549", "total_amount": "4080"}},
                        "b.jpg": {"data": {"lr_number": "77", "total_amount": "50"}}}}
    report = run.build_report(df, results)
    from lr_verify.fields.match import build_checks
    checks = build_checks(report, df, settings)
    assert dict(zip(checks["manifest_id"], checks["Action"])) == {1: "OK", 2: "Fill LR number"}
    path = run.write(report, run.summary(report), checks)
    xl = pd.ExcelFile(path)
    assert xl.sheet_names[:2] == ["By FC", "LR check"]
    assert "Correct LR No" in pd.read_excel(path, sheet_name="LR check").columns


def test_prefer_system_match_on_disagreement():
    from lr_verify.fields.parse import merge_readings, prefer_system_match

    main = clean_reading({"lr_number": "4064", "total_amount": "8600", "confidence": 0.9})
    fb = clean_reading({"lr_number": "9793", "total_amount": "860"})
    f = prefer_system_match(merge_readings(main, fb, "8b", "4b"), fb, "4b", "9793", [860.0, None])
    assert f["lr_number"] == "9793" and f["lr_source"] == "4b" and f["lr_confidence"] == "fallback = system"
    assert f["lr_amount"] == 860.0 and f["amount_confidence"] == "fallback = system"
    f = prefer_system_match(merge_readings(main, fb, "8b", "4b"), fb, "4b", "1111", [5.0])
    assert f["lr_number"] == "4064" and f["lr_confidence"] == "disagree"          # neither matches: keep main


def test_ground_team_workbook(tmp_path):
    from lr_verify.config import Settings
    from lr_verify.fields import ground
    from lr_verify.fields.match import build_checks
    from lr_verify.fields.runner import FieldsRun

    run = FieldsRun(Settings(raw={"paths": {"cache_dir": str(tmp_path)}, "fields": {"fallback_model": "fb"}}),
                    ["main"])
    df = pd.DataFrame([
        {"manifest_id": 1, "fc": "RJ02", "state": "Rajasthan", "lr_number": "4549", "freight_amount": 790.0,
         "cn_amount": 790.0, "image_path": "a.jpg", "package_codes": "PKG-1, PKG-2", "package_count": 2},
        {"manifest_id": 2, "fc": "RJ02", "state": "Rajasthan", "lr_number": None, "freight_amount": 50.0,
         "cn_amount": None, "image_path": "b.jpg", "package_codes": "PKG-3", "package_count": 1}])
    results = {"main": {"a.jpg": {"data": {"lr_number": "4549", "total_amount": "490"}},
                        "b.jpg": {"data": {"lr_number": "77", "total_amount": "50"}}}}
    checks = build_checks(run.build_report(df, results), df)
    path = ground.write(checks, df, tmp_path, "test")
    xl = pd.read_excel(path, sheet_name=None)
    assert list(xl) == ["Summary", "LR check", "Packages", "How to use"]
    assert not any("dherence" in c or "pts" in c for c in xl["LR check"].columns)
    lrs = xl["LR check"].set_index("Manifest ID")
    assert lrs.loc[1, "Action"] == "Check amount" and lrs.loc[1, "Package IDs"] == "PKG-1, PKG-2"
    assert lrs.loc[1, "Reason"] == ("LR amount Rs 490 is Rs 300 lower than system freight (no LR amount "
                                    "entered) Rs 790")
    assert lrs.loc[2, "Reason"] == "No LR number in system - photo shows 77"
    assert lrs.loc[2, "LR No (system)"] == "not filled"
    assert list(xl["Packages"]["Package ID"]) == ["PKG-1", "PKG-2", "PKG-3"]
    summ = xl["Summary"]
    assert list(summ.columns) == ["State", "Unique packages", "Unique LR", "Name mismatch",
                                  "LR number mismatch", "Amount mismatch"]
    assert summ.iloc[-1].to_dict() == {"State": "All", "Unique packages": 3, "Unique LR": 2, "Name mismatch": 0,
                                       "LR number mismatch": 1, "Amount mismatch": 1}


def test_day_wise_master(tmp_path):
    """Each run adds to the history; a manifest seen again replaces its old row (no double count)."""
    from lr_verify.fields import ground

    def checks(rows):
        return pd.DataFrame([{"manifest_id": m, "state": st, "lr_group": g, "dispatch_on": d, "Photo check": ph,
                              "Transporter check": nm, "LR No check": lr, "Amount mismatch": ap}
                             for m, st, g, d, ph, nm, lr, ap in rows])
    full = pd.DataFrame({"manifest_id": [1, 2, 3, 4], "package_codes": ["P1, P2", "P3", "P4", None],
                         "package_count": [2, 1, 1, 3]})
    day1 = checks([(1, "MH", 1, "2026-11-01", "ok", "different", "match", False),
                   (2, "MH", 1, "2026-11-01", "ok", "match", "different", False),   # same LR as 1
                   (3, "RJ", 3, "2026-11-01", "not an LR", "different", "not read", None)])
    ground.update_master(ground.lr_flags(checks=day1, full=full), tmp_path, "r1")
    day2 = checks([(3, "RJ", 3, "2026-11-01", "ok", "match", "match", False),        # re-run fixes manifest 3
                   (4, "RJ", 4, None, "ok", "match", "missing in system", True)])
    path = ground.update_master(ground.lr_flags(day2, full, "2026-11-02"), tmp_path, "r2")
    d = pd.read_excel(path, sheet_name="Day-wise", dtype={"Date": str}).set_index(["Date", "State"])
    assert d.loc[("2026-11-01", "MH")].to_dict() == {"Unique packages": 3, "Unique LR": 1, "Name mismatch": 1,
                                                     "LR number mismatch": 1, "Amount mismatch": 0}
    assert d.loc[("2026-11-01", "RJ"), "Name mismatch"] == 0 and d.loc[("2026-11-01", "All"), "Unique LR"] == 2
    assert d.loc[("2026-11-02", "RJ")].to_dict() == {"Unique packages": 3, "Unique LR": 1, "Name mismatch": 0,
                                                     "LR number mismatch": 1, "Amount mismatch": 1}
    m = pd.read_excel(path, sheet_name="Month-wise").set_index(["Month", "State"])
    assert m.loc[("2026-11", "RJ"), "Unique LR"] == 2 and m.loc[("All", "All"), "Unique LR"] == 3
    t = pd.read_excel(path, sheet_name="Trend - Amount mismatch").set_index("State")
    assert t.loc["RJ", "2026-11-02"] == 1 and list(t.index)[-1] == "All"


def test_agrostar_codes_are_never_lr_numbers():
    """2026-10-29 run: the 8B read 'LR No UIMHP2-27-7743' off a WhatsApp screenshot, and the
    system had the package code 'UICTR1-27-4430' as its LR number."""
    from lr_verify.fields.parse import is_own_code, merge_readings

    assert is_own_code("LR No UIMHP2-27-7743") and is_own_code("uictr1 27 4430")
    assert not is_own_code("GNT/2670") and not is_own_code("BRY6846-2") and not is_own_code(None)
    rd = clean_reading({"is_lorry_receipt": True, "lr_number": "LR No UIMHP2-27-7743"})
    assert rd["lr_number"] is None and rd["lr_number_raw"] is None and rd["own_code_as_lr"]
    assert score_lr("4430", "UICTR1-27-4430") == "no_system"
    # the main model read nothing usable and the fallback says "not an LR" -> not an LR
    final = merge_readings(rd, clean_reading({"is_lorry_receipt": False}))
    assert final["is_lorry_receipt"] is False
    # ... but a fallback "not an LR" does not overrule a main reading that found values
    found = clean_reading({"is_lorry_receipt": True, "lr_number": "15040", "total_amount": "480"})
    assert merge_readings(found, clean_reading({"is_lorry_receipt": False}))["is_lorry_receipt"] is True


def test_reason_mentions_lr_digit_when_amount_differs():
    from lr_verify.fields.ground import reason

    r = pd.Series({"Action": "Check amount", "Photo check": "ok", "LR No check": "one digit off",
                   "Amount check": "LR lower", "Photo LR No": "10126", "System LR No": "10128",
                   "Manifests on this LR": 1, "Difference (Rs)": -300.0, "Group Freight": None,
                   "System Freight": 2120.0, "System CN": None, "Photo LR Amount": 1820.0})
    assert reason(r) == ("LR amount Rs 1,820 is Rs 300 lower than system freight Rs 2,120; "
                         "LR number also differs by one digit (photo 10126, system 10128)")


def test_transporter_check(tmp_path):
    """v2: transporter on the photo vs system."""
    from lr_verify.config import Settings
    from lr_verify.fields import ground
    from lr_verify.fields.match import amount_mismatch, build_checks
    from lr_verify.fields.name_check import NameChecker
    from lr_verify.fields.runner import FieldsRun

    names = NameChecker(name_map={"arional transport": "National Transport Company"})
    assert names.check("Shree Maruti Courier", "B2B-Shree Maruti Courier Services-1234")[0] == "match"
    assert names.check("Arional Transport", "National Transport Company")[0] == "match"   # hand map
    assert names.check("Patel Roadways", "Maharaj Transport")[0] == "different"
    assert names.check("AgroStar (ULink Agritech)", "Maharaj Transport")[0] == "not read"
    assert names.check(None, "Maharaj Transport")[0] == "not read"
    assert names.check("Patel Roadways", None)[0] == "no system name"

    assert amount_mismatch("LR lower", -30.0, 790.0) is False and amount_mismatch("LR lower", -300.0, 790.0)
    assert amount_mismatch("doubtful reading", 9000.0, 790.0) is None
    assert amount_mismatch("no system amount", None, None) is True and amount_mismatch("match", 0.0, 790.0) is False

    run = FieldsRun(Settings(raw={"paths": {"cache_dir": str(tmp_path)}, "fields": {"fallback_model": "fb"}}),
                    ["main"])
    df = pd.DataFrame([
        {"manifest_id": 1, "fc": "RJ02", "state": "Rajasthan", "transport_name": "Maharaj Transport",
         "lr_number": "4549", "freight_amount": 790.0, "image_path": "a.jpg"},
        {"manifest_id": 2, "fc": "MH01", "state": "Maharashtra", "transport_name": "Maharaj Transport",
         "lr_number": "880", "freight_amount": 500.0, "image_path": "b.jpg"}])
    results = {"main": {
        "a.jpg": {"data": {"lr_number": "4549", "total_amount": "790", "transporter_name": "Maharaj Transport"}},
        "b.jpg": {"data": {"lr_number": "880", "total_amount": "500", "transporter_name": "Patel Roadways"}}}}
    report = run.build_report(df, results)
    assert list(report["Final | Transporter"]) == ["Maharaj Transport", "Patel Roadways"]
    checks = build_checks(report, df, names=names).set_index("manifest_id")
    assert checks.loc[1, "Action"] == "OK" and checks.loc[2, "Action"] == "Check transporter"
    assert "Adherence %" not in checks.columns
    path = ground.write(checks.reset_index(), df, tmp_path, "t")
    xl = pd.read_excel(path, sheet_name=None)
    lrs = xl["LR check"].set_index("Manifest ID")
    assert lrs.loc[2, "Transporter (on photo)"] == "Patel Roadways"
    assert lrs.loc[2, "Reason"] == "Transporter on photo 'Patel Roadways' is not system 'Maharaj Transport'"
    assert "Adherence" not in xl


def test_learn_from_ground_team_verdicts(tmp_path):
    """Reviewer verdicts in LR_check_*.xlsx -> labels -> the next run uses them."""
    from openpyxl import load_workbook

    from lr_verify.config import Settings
    from lr_verify.fields import ground, review
    from lr_verify.fields.match import build_checks
    from lr_verify.fields.name_check import NameChecker
    from lr_verify.fields.runner import FieldsRun

    settings = Settings(raw={"paths": {"cache_dir": str(tmp_path / "cache"), "feedback_dir": str(tmp_path / "fb"),
                                       "output_dir": str(tmp_path / "out"), "knowledge_dir": str(tmp_path / "k")},
                             "fields": {"fallback_model": "fb"}})
    (tmp_path / "out").mkdir()
    run = FieldsRun(settings, ["main"])
    df = pd.DataFrame([
        {"manifest_id": 1, "fc": "RJ02", "state": "RJ", "transport_name": "Maharaj Transport",
         "lr_number": "4549", "freight_amount": 790.0, "image_path": "a.jpg"},     # amount misread
        {"manifest_id": 2, "fc": "RJ02", "state": "RJ", "transport_name": "Maharaj Transport",
         "lr_number": "880", "freight_amount": 500.0, "image_path": "b.jpg"},      # same company, other name
        {"manifest_id": 3, "fc": "RJ02", "state": "RJ", "transport_name": "Shiv Cargo",
         "lr_number": "123", "freight_amount": 1000.0, "image_path": "c.jpg"}])    # legit higher LR amount
    results = {"main": {
        "a.jpg": {"data": {"lr_number": "4549", "total_amount": "190", "transporter_name": "Maharaj Transport"}},
        "b.jpg": {"data": {"lr_number": "880", "total_amount": "500", "transporter_name": "MR Logistics"}},
        "c.jpg": {"data": {"lr_number": "123", "total_amount": "1600", "transporter_name": "Shiv Cargo"}}}}
    names = NameChecker(name_map={})
    checks = build_checks(run.build_report(df, results), df, names=names).set_index("manifest_id")
    assert list(checks.loc[[1, 2, 3], "Action"]) == ["Check amount", "Check transporter", "Check amount"]
    path = ground.write(checks.reset_index(), df, tmp_path / "out", "20261103_0900")

    wb = load_workbook(path)
    ws = wb["LR check"]
    assert any(dv.formula1.startswith('"System wrong') for dv in ws.data_validations.dataValidation)
    head = {c.value: c.column for c in ws[1]}
    for row in range(2, ws.max_row + 1):
        mid = ws.cell(row, head["Manifest ID"]).value
        v = {1: ("Photo read wrong", {"Correct Amount": 790}), 2: ("Flag not needed", {}),
             3: ("flag not needed", {"Reviewer Note": "LR has hamali"})}[mid]
        ws.cell(row, head["Verdict"]).value = v[0]
        for col, val in v[1].items():
            ws.cell(row, head[col]).value = val
    wb.save(path)

    knowledge, summary = review.learn(settings)
    assert summary["labels_total"] == 3 and summary["corrections"] == 1 and summary["aliases"] == 1
    assert review.learn(settings)[1]["workbooks"] == []                      # unchanged file: not re-read
    rep = pd.read_excel(tmp_path / "out" / review.REPORT_FILE, sheet_name="By field").set_index("Field")
    assert rep.loc["Amount", "Model misread"] == 1 and rep.loc["LR number", "Model misread"] == 0

    run.reviews = knowledge
    report = run.build_report(df, results)
    assert report.set_index("manifest_id").loc[1, "Final | Amount from"] == "reviewer"
    again = build_checks(report, df, names=NameChecker(name_map={}, reviews=knowledge),
                         reviews=knowledge).set_index("manifest_id")
    assert list(again.loc[[1, 2, 3], "Action"]) == ["OK", "OK", "OK"]
    assert again.loc[3, "Accepted by reviewer"] and not again.loc[2, "Amount mismatch"]
    lrs = ground.lr_sheet(again.reset_index(), df).set_index("Manifest ID")
    assert lrs.loc[1, "Reason"] == "OK - with the value a reviewer corrected earlier"
    assert lrs.loc[3, "Reason"] == "OK - a reviewer marked this flag 'Flag not needed' earlier"


def test_amount_is_checked_against_the_lr_amount_entered(tmp_path):
    """2026-11-16 UIMPJ2-27-11287 (manifest 2504315): team entered LR amount 1110 = photo, but the
    package freight_charge was 1710 (per-box extra added). The check must use the entered amount."""
    from lr_verify.config import Settings
    from lr_verify.fields import ground
    from lr_verify.fields.match import amount_check, build_checks
    from lr_verify.fields.name_check import NameChecker
    from lr_verify.fields.runner import FieldsRun

    assert amount_check(1110, None, 1710, 1710, 1, None, None, system_lr=1110) == ("match", 0.0)
    assert amount_check(1710, None, 1710, 1710, 1, None, None, system_lr=1110) == ("LR higher", 600.0)
    assert amount_check(1710, None, 1710, None, 1, None, None, system_lr=0) == ("match", 0.0)   # none entered
    assert amount_check(1000, None, 700, None, 2, 1300, None, system_lr=400, group_lr=1000)[0] \
        == "match (LR covers 2 manifests)"

    run = FieldsRun(Settings(raw={"paths": {"cache_dir": str(tmp_path)}, "fields": {"fallback_model": "fb"}}),
                    ["main"])
    df = pd.DataFrame([
        {"manifest_id": 2504315, "fc": "JBL02", "state": "MP", "transport_name": "Shri Shubham Cargo Movers",
         "lr_number": "SHRI SHUBHAM CARGO MOVERS-17727", "system_lr_amount": 1110, "freight_amount": 1710.0,
         "cn_amount": 1710.0, "image_path": "a.jpg"},
        {"manifest_id": 2, "fc": "JBL02", "state": "MP", "transport_name": "Shri Shubham Cargo Movers",
         "lr_number": "17800", "system_lr_amount": 900, "freight_amount": 1500.0, "cn_amount": None,
         "image_path": "b.jpg"}])
    results = {"main": {
        "a.jpg": {"data": {"lr_number": "17727", "total_amount": "1110",
                           "transporter_name": "Shri Shubham Cargo Movers"}},
        "b.jpg": {"data": {"lr_number": "17800", "total_amount": "1500",
                           "transporter_name": "Shri Shubham Cargo Movers"}}}}
    report = run.build_report(df, results).set_index("manifest_id")
    assert report.loc[2504315, "Final | Amt vs LR Amount"] == "equal"
    checks = build_checks(report.reset_index(), df, names=NameChecker(name_map={}))
    c = checks.set_index("manifest_id")
    assert c.loc[2504315, "Amount check"] == "match" and c.loc[2504315, "Action"] == "OK"
    assert c.loc[2504315, "Amount compared with"] == "LR amount (system)"
    assert c.loc[2, "Action"] == "Check amount" and bool(c.loc[2, "Amount mismatch"])
    lrs = ground.lr_sheet(checks, df).set_index("Manifest ID")
    assert lrs.loc[2504315, "LR Amount (system)"] == 1110 and lrs.loc[2504315, "Freight (system)"] == 1710
    assert lrs.loc[2, "Reason"] == "LR amount Rs 1,500 is Rs 600 higher than LR amount entered in system Rs 900"


def test_v3_batched_reading_and_compare(tmp_path, monkeypatch):
    """v3 speed: several photos per generate() call; garbled ones re-read alone; OOM -> one by one."""
    import json

    from PIL import Image

    from lr_verify.config import Settings
    from lr_verify.fields import reader as rd
    from lr_verify.fields.reader import FieldReader

    paths = []
    for i in range(3):
        p = tmp_path / f"p{i}.jpg"
        Image.new("RGB", (60, 40), "white").save(p)
        paths.append(p)
    r = FieldReader(Settings(raw={"fields": {"batch_size": 3}, "paths": {"models_dir": str(tmp_path)}}), "x")
    r._model = object()                                        # load() is a no-op
    calls = []
    monkeypatch.setattr(r, "_ask_many", lambda ims: calls.append(len(ims)) or
                        ['{"lr_number": "11"}', "!!!!!!!!!!!!!!!!!!!!", '{"lr_number": "33"}'])
    monkeypatch.setattr(r, "read", lambda p, rotation=0: {"data": {"lr_number": "22"}, "seconds": 1.0,
                                                          "prompt_version": rd.PROMPT_VERSION})
    out = r.read_many(paths, [0, 0, 0])
    assert calls == [3] and [o["data"]["lr_number"] for o in out] == ["11", "22", "33"]
    assert out[0]["batch"] == 3 and out[1]["batch"] == 3

    def oom(ims):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(r, "_ask_many", oom)
    monkeypatch.setattr(r, "close", lambda: None)
    out = r.read_many(paths, [0, 0, 0])
    assert r.batch_size == 1 and [o["data"]["lr_number"] for o in out] == ["22", "22", "22"]

    import importlib.util
    spec = importlib.util.spec_from_file_location("cmp", "scripts/compare_v3_speed.py")
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    for sub, lr, secs in (("v2", "4549", 16.0), ("v3", "4549", 6.0)):
        (tmp_path / sub).mkdir()
        for stem, amt in (("a", "790"), ("b", "500")):
            (tmp_path / sub / f"{stem}.json").write_text(json.dumps(
                {"data": {"lr_number": lr, "total_amount": amt if (sub, stem) != ("v3", "b") else "50"},
                 "seconds": secs, "answer": "x" * (300 if sub == "v2" else 120)}), encoding="utf-8")
    summary, detail = cmp.compare(tmp_path / "v2", tmp_path / "v3")
    s = dict(zip(summary["Measure"], summary["Value"]))
    assert s["Photos read by both"] == 2 and s["Amount same %"] == 50 and s["Speed-up"] == 2.67
    assert detail.iloc[0]["photo"] == "b"                      # differences first
