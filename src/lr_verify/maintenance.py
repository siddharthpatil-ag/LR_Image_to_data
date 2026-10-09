"""Housekeeping: keep the data folder small.

Downloaded LR photos are a scratch copy of what the agroex server holds; once an
image has its OCR result cached (data/cache/<engine>/<id>.json) nothing in the
pipeline or the learning loop needs the pixels any more. The pipeline deletes each
photo right after reading it (storage.keep_images: false); `lr-verify clean` does
the same for anything left behind by older runs or aborted downloads.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from .config import Settings

log = logging.getLogger(__name__)


def cached_image_ids(settings: Settings) -> set[str]:
    cache_dir = settings.path("paths.cache_dir")
    return {p.stem for p in cache_dir.glob("*/*.json")}


def clean_images(settings: Settings, all_images: bool = False, dry_run: bool = False) -> dict:
    images_dir = settings.path("paths.images_dir")
    cached = cached_image_ids(settings)
    deleted = kept = 0
    freed = 0
    for img in sorted(images_dir.glob("*")):
        if not img.is_file() or img.name == ".gitkeep":
            continue
        if all_images or img.stem in cached:
            freed += img.stat().st_size
            deleted += 1
            if not dry_run:
                try:
                    img.unlink()
                except OSError as exc:
                    log.warning("could not delete %s: %s", img, exc)
        else:
            kept += 1
    log.info("clean images: %d deleted (%.1f MB), %d kept (no OCR cache yet)%s",
             deleted, freed / 1e6, kept, " [dry run]" if dry_run else "")
    return {"deleted": deleted, "kept": kept, "mb": freed / 1e6}


def clean_outputs(settings: Settings, days: int, dry_run: bool = False) -> dict:
    """Reports older than `days`. The reviewed copies live in the feedback folder, so
    the originals in output/ are safe to drop once the team has picked them up."""
    output_dir = settings.path("paths.output_dir")
    cutoff = time.time() - days * 86400
    deleted, freed = 0, 0
    for f in output_dir.rglob("lr_verification_*"):
        if f.is_file() and f.stat().st_mtime < cutoff:
            freed += f.stat().st_size
            deleted += 1
            if not dry_run:
                f.unlink()
    return {"deleted": deleted, "mb": freed / 1e6}
