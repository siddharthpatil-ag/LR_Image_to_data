"""Data-root overrides, image clean-up and the per-FC output split."""
from pathlib import Path

import pandas as pd
import pytest

from lr_verify.config import Settings, load_settings
from lr_verify.maintenance import clean_images
from lr_verify.pipeline import VerificationPipeline, _discard


def _settings(tmp_path: Path, **extra) -> Settings:
    raw = {
        "paths": {
            "raw_dir": "data/raw", "images_dir": "data/images", "cache_dir": "data/cache",
            "output_dir": "data/output", "models_dir": "data/models", "logs_dir": "logs",
            "feedback_dir": "data/feedback", "knowledge_dir": "data/knowledge",
        },
        "matching": {"thresholds": {"match": 85, "review": 60}},
    }
    raw.update(extra)
    return Settings(raw=raw, root=tmp_path)


def test_data_root_env_moves_the_data_tree_but_not_logs(tmp_path: Path, monkeypatch):
    s = _settings(tmp_path)
    assert s.path("paths.images_dir") == tmp_path / "data" / "images"
    drive = tmp_path / "MyDrive" / "LR_verify"
    monkeypatch.setenv("LR_DATA_ROOT", str(drive))
    assert s.path("paths.images_dir") == drive / "images"
    assert s.path("paths.knowledge_dir") == drive / "knowledge"
    assert s.learned_path == drive / "knowledge" / "learned.yaml"
    assert s.path("paths.logs_dir") == tmp_path / "logs"            # logs stay with the code
    monkeypatch.setenv("LR_PATH_IMAGES_DIR", str(tmp_path / "scratch"))
    assert s.path("paths.images_dir") == tmp_path / "scratch"      # single-entry override wins


def test_learned_thresholds_are_read_from_the_knowledge_folder(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "settings.yaml").write_text(
        "paths:\n  raw_dir: data/raw\n  images_dir: data/images\n  cache_dir: data/cache\n"
        "  output_dir: data/output\n  models_dir: data/models\n  logs_dir: logs\n"
        "  feedback_dir: data/feedback\n  knowledge_dir: data/knowledge\n"
        "matching:\n  thresholds:\n    match: 85\n    review: 60\n", encoding="utf-8")
    root = tmp_path / "drive"
    (root / "knowledge").mkdir(parents=True)
    (root / "knowledge" / "learned.yaml").write_text(
        "matching:\n  thresholds:\n    match: 84.5\n    review: 45.0\n_meta:\n  labels: 169\n", encoding="utf-8")
    monkeypatch.setenv("LR_DATA_ROOT", str(root))
    s = load_settings(cfg / "settings.yaml")
    assert s.get("matching.thresholds") == {"match": 84.5, "review": 45.0}
    assert "_meta" not in s.raw


def test_clean_images_deletes_only_cached_photos(tmp_path: Path):
    s = _settings(tmp_path)
    images, cache = s.path("paths.images_dir"), s.path("paths.cache_dir") / "easyocr"
    images.mkdir(parents=True)
    cache.mkdir(parents=True)
    (images / "aaa.jpg").write_bytes(b"x" * 2000)
    (images / "bbb.jpg").write_bytes(b"x" * 2000)
    (cache / "aaa.json").write_text("{}", encoding="utf-8")

    dry = clean_images(s, dry_run=True)
    assert dry["deleted"] == 1 and dry["kept"] == 1 and (images / "aaa.jpg").exists()
    real = clean_images(s)
    assert real["deleted"] == 1 and not (images / "aaa.jpg").exists() and (images / "bbb.jpg").exists()
    assert clean_images(s, all_images=True)["deleted"] == 1 and not any(images.glob("*.jpg"))


def test_discard_is_silent_for_missing_files(tmp_path: Path):
    _discard(tmp_path / "nope.jpg")                       # no exception
    f = tmp_path / "x.jpg"
    f.write_bytes(b"1")
    _discard(f)
    assert not f.exists()


@pytest.mark.parametrize("split_by", [None, "fc"])
def test_write_report_can_split_per_fc(tmp_path: Path, split_by):
    s = _settings(tmp_path, output={"split_by": split_by}, storage={"keep_images": False})
    pipe = VerificationPipeline.__new__(VerificationPipeline)   # skip engines / downloader
    pipe.output_dir = s.path("paths.output_dir")
    pipe.output_dir.mkdir(parents=True)
    pipe.split_by = split_by
    report = pd.DataFrame({
        "package_code": ["P1", "P2", "P3"], "fc": ["Nagpur/MH", "Nagpur/MH", "Indore/MP"],
        "transport_name": ["A", "B", "C"], "remarks": ["Matched", "Not Matched", "Need Human Review"],
        "verdict": ["MATCH", "MISMATCH", "REVIEW"],
    })
    csv = pipe.write_report(report)
    assert csv.exists() and csv.with_suffix(".xlsx").exists()
    per_fc = sorted(p.relative_to(pipe.output_dir).as_posix() for p in pipe.output_dir.rglob("fc/*/*.xlsx"))
    if split_by:
        assert len(per_fc) == 2 and per_fc[0].startswith("fc/Indore_MP/") and per_fc[1].startswith("fc/Nagpur_MH/")
    else:
        assert per_fc == []
