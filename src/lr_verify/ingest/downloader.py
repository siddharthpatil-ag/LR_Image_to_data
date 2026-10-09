"""Download LR images from the agroex endpoint with retries, caching and de-duplication.

The endpoint (https://agroex.agrostar.in/api/v3/lorryreceiptimage/?manifestId=...) is slow:
one image takes 5-12 s even when idle and the server stalls when hit with many parallel
requests (every request then dies with a read timeout). So: few workers, generous timeout,
exponential backoff, and a circuit breaker that aborts the run when the server stops
answering instead of grinding through hundreds of hopeless retries.
"""
from __future__ import annotations

import hashlib
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from ..config import Settings

log = logging.getLogger(__name__)
_HEADERS = {"User-Agent": "lr-verify/0.1 (agrostar logistics audit)"}


class ImageServerDown(RuntimeError):
    """Raised when too many downloads fail in a row (server down / network gone)."""


class ImageDownloader:
    def __init__(self, settings: Settings):
        self.images_dir = settings.path("paths.images_dir")
        self.connect_timeout = settings.get("download.connect_timeout_sec", 15)
        self.timeout = settings.get("download.timeout_sec", 90)
        self.retries = settings.get("download.retries", 4)
        self.backoff = settings.get("download.backoff_sec", 5)
        self.max_workers = settings.get("download.max_workers", 2)
        self.max_consecutive_failures = settings.get("download.max_consecutive_failures", 10)
        self.dedupe_on = settings.get("download.dedupe_on", "lr_image_path")
        self.session = requests.Session()
        self.session.headers.update(_HEADERS)
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._abort = threading.Event()

    # ---- single image -------------------------------------------------------
    @staticmethod
    def _image_key(row: pd.Series, dedupe_on: str) -> str:
        """Stable file key: the server path if available, else the manifest id."""
        val = row.get(dedupe_on)
        if isinstance(val, str) and val.strip():
            return hashlib.sha1(val.strip().encode()).hexdigest()[:16]
        return f"manifest_{row['manifest_id']}"

    def target_path(self, row: pd.Series) -> Path:
        return self.images_dir / f"{self._image_key(row, self.dedupe_on)}.jpg"

    def _note(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._consecutive_failures = 0
            else:
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.max_consecutive_failures:
                    self._abort.set()

    def fetch(self, url: str, dest: Path) -> Path:
        if dest.exists() and dest.stat().st_size > 1024:
            return dest
        last_err: Exception | None = None
        for attempt in range(1, self.retries + 1):
            if self._abort.is_set():
                raise ImageServerDown("aborted: image server is not responding")
            try:
                resp = self.session.get(url, timeout=(self.connect_timeout, self.timeout))
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "")
                if "image" not in ctype:
                    raise ValueError(f"unexpected content-type {ctype!r} (login wall?)")
                if len(resp.content) < 1024:
                    raise ValueError(f"image too small ({len(resp.content)} bytes)")
                dest.write_bytes(resp.content)
                self._note(ok=True)
                return dest
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                self._note(ok=False)
                log.warning("download failed (%d/%d) %s: %s", attempt, self.retries, url, exc)
                if attempt < self.retries:
                    # 5, 10, 20, ... seconds plus jitter so the workers do not retry in lock-step
                    time.sleep(self.backoff * (2 ** (attempt - 1)) + random.uniform(0, 2))
        raise RuntimeError(f"giving up on {url}: {last_err}")

    # ---- batch --------------------------------------------------------------
    def download_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds `image_path` and `download_error` columns. Shared images are fetched once.
        Raises ImageServerDown when the endpoint stops answering altogether."""
        df = df.copy()
        df["image_path"] = [str(self.target_path(r)) for _, r in df.iterrows()]
        df["download_error"] = None

        unique = df.drop_duplicates("image_path")
        todo = [(r["lr_image_link"], Path(r["image_path"])) for _, r in unique.iterrows()]
        cached = sum(1 for _, dest in todo if dest.exists() and dest.stat().st_size > 1024)
        log.info("downloading %d unique images for %d rows (%d already cached, %d workers)",
                 len(todo), len(df), cached, self.max_workers)

        self._consecutive_failures, errors = 0, {}
        self._abort.clear()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self.fetch, url, dest): dest for url, dest in todo}
            with tqdm(total=len(futures), unit="img", desc="download") as bar:
                for fut in as_completed(futures):
                    dest = futures[fut]
                    try:
                        fut.result()
                    except Exception as exc:  # noqa: BLE001
                        errors[str(dest)] = str(exc)
                    bar.update(1)
        if self._abort.is_set():
            raise ImageServerDown(
                f"{self._consecutive_failures} downloads failed in a row - the LR image server "
                f"(agroex.agrostar.in) is not responding. Nothing was verified; run again later "
                f"(already downloaded images are kept in {self.images_dir})."
            )
        if errors:
            df["download_error"] = df["image_path"].map(errors)
            log.warning("%d images failed to download", len(errors))
        return df
