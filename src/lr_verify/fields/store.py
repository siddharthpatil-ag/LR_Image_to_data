"""Model weights kept in Drive (`paths.models_dir`) and copied to the local disk before reading.

    LR_verify/models/Qwen3-VL-8B-Instruct-nf4/   <- 8B already shrunk to 4 bit (~6-7 GB), only used that way
    LR_verify/models/Qwen3-VL-4B-Instruct/       <- 4B as published (~9 GB): also the base for our own model

The first run builds the Drive copy (download from Hugging Face; the nf4 copy is quantised on the
GPU and saved). Every later run copies Drive -> local disk, no internet download. `.complete`
is written last, so a copy cut off halfway is rebuilt on the next run.
"""
from __future__ import annotations

import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

from ..config import Settings

log = logging.getLogger(__name__)
WEIGHT_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.jinja"]


def stored_name(repo: str, quant: str) -> str:
    """Folder name of a model in Drive and on the local disk."""
    name = repo.split("/")[-1]
    return f"{name}-nf4" if quant == "nf4" else name


def preset(settings: Settings, key: str) -> tuple[str, str]:
    p = (settings.get("fields.models", {}) or {}).get(key) or {"repo": key}
    return p["repo"], p.get("quant", "fp16")


def _size_gb(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9


def _download(repo: str, target: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, local_dir=str(target), allow_patterns=WEIGHT_PATTERNS)


def _quantise(source: Path, target: Path) -> None:
    """Load the published weights in nf4 on the GPU (the same setting the reader uses) and save them."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForImageTextToText.from_pretrained(str(source), dtype=torch.float16, device_map="auto",
                                                        quantization_config=quant)
    model.save_pretrained(str(target), safe_serialization=True)
    AutoProcessor.from_pretrained(str(source)).save_pretrained(str(target))
    del model
    torch.cuda.empty_cache()


def build_store(settings: Settings, key: str, work_dir: Path) -> Path:
    """Put the model into Drive (paths.models_dir) unless it is already complete there."""
    repo, quant = preset(settings, key)
    store = settings.path("paths.models_dir") / stored_name(repo, quant)
    if (store / ".complete").exists():
        return store
    if store.exists():
        shutil.rmtree(store)                                   # an earlier copy stopped halfway
    t0 = time.time()
    download = work_dir / "_download" / repo.split("/")[-1]
    log.info("%s: downloading %s from Hugging Face", key, repo)
    _download(repo, download)
    if quant == "nf4":
        log.info("%s: shrinking to 4 bit and saving to %s", key, store)
        _quantise(download, store)
    else:
        log.info("%s: copying to %s", key, store)
        shutil.copytree(download, store, ignore=shutil.ignore_patterns(".cache"))
    shutil.rmtree(download, ignore_errors=True)
    (store / ".complete").write_text(f"{repo}\nquant={quant}\nsaved={datetime.now():%Y-%m-%d %H:%M}\n")
    log.info("%s: %.1f GB in Drive after %.0f s", key, _size_gb(store), time.time() - t0)
    return store


def ensure_local(settings: Settings, key: str, local_dir: Path) -> Path:
    """Model ready on the local disk: copied from Drive (built there first when missing)."""
    repo, quant = preset(settings, key)
    local = Path(local_dir) / stored_name(repo, quant)
    if (local / ".complete").exists():
        log.info("%s: already on the local disk (%s)", key, local)
        return local
    store = build_store(settings, key, Path(local_dir))
    if local.exists():
        shutil.rmtree(local)
    t0 = time.time()
    shutil.copytree(store, local)
    log.info("%s: copied %.1f GB from Drive in %.0f s", key, _size_gb(local), time.time() - t0)
    return local
