"""Configuration loading: settings.yaml + learned.yaml + environment overrides.

Where the data lives is decided at run time, not in the code:

    LR_DATA_ROOT=<folder>        every `paths.*` entry that starts with "data/" is
                                 resolved inside <folder> instead of the project.
                                 e.g. a Google Drive folder:  G:\My Drive\LR_verify
                                 or on Colab:                 /content/drive/MyDrive/LR_verify
    LR_PATH_<KEY>=<folder>       override one entry, e.g. LR_PATH_IMAGES_DIR=/content/images
                                 (images are disposable: keep them on fast local disk)

Nothing else changes: the same settings.yaml, the same CLI, the same workbooks.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.yaml"
DATA_ROOT_ENV = "LR_DATA_ROOT"
PATH_ENV_PREFIX = "LR_PATH_"
LEARNED_FILE = "learned.yaml"           # lives in paths.knowledge_dir (it is model state)
PATH_KEYS = ("paths.raw_dir", "paths.images_dir", "paths.cache_dir", "paths.output_dir",
             "paths.models_dir", "paths.logs_dir", "paths.feedback_dir", "paths.knowledge_dir")


@dataclass
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)
    root: Path = PROJECT_ROOT

    # ---- helpers -----------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, dotted: str) -> Path:
        """Resolve a `paths.*` entry, honouring LR_PATH_<KEY> and LR_DATA_ROOT."""
        override = os.getenv(PATH_ENV_PREFIX + dotted.split(".")[-1].upper())
        if override:
            return Path(override).expanduser()
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"settings: missing path '{dotted}'")
        p = Path(value)
        if p.is_absolute():
            return p
        data_root = os.getenv(DATA_ROOT_ENV) or self.get("paths.data_root")
        if data_root and p.parts and p.parts[0] == "data":
            return Path(data_root).expanduser() / Path(*p.parts[1:])
        return self.root / p

    @property
    def data_root(self) -> Path:
        """Folder that holds the data tree (project/data by default)."""
        return Path(os.getenv(DATA_ROOT_ENV) or self.get("paths.data_root") or (self.root / "data")).expanduser()

    @property
    def learned_path(self) -> Path:
        return self.path("paths.knowledge_dir") / LEARNED_FILE

    # ---- frequently used ----------------------------------------------------
    @property
    def bq_project(self) -> str:
        return os.getenv("BQ_PROJECT_ID") or self.get("bigquery.project_id")

    @property
    def anthropic_api_key(self) -> str | None:
        return os.getenv("ANTHROPIC_API_KEY") or None


def load_settings(path: str | Path | None = None) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    settings_path = Path(path) if path else DEFAULT_SETTINGS
    with open(settings_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    settings = Settings(raw=raw, root=PROJECT_ROOT)
    # values learned from reviewed feedback (written by `lr-verify learn`) override the
    # defaults. New location: <knowledge_dir>/learned.yaml; the old config/learned.yaml
    # is still honoured for existing installs.
    for learned in (settings.learned_path, settings_path.parent / LEARNED_FILE):
        if learned.exists():
            with open(learned, "r", encoding="utf-8") as fh:
                _deep_update(raw, {k: v for k, v in (yaml.safe_load(fh) or {}).items() if not k.startswith("_")})
            break
    for key in PATH_KEYS:
        settings.path(key).mkdir(parents=True, exist_ok=True)
    for sub in ("incoming", "processed", "incoming_v2"):
        (settings.path("paths.raw_dir") / sub).mkdir(exist_ok=True)
    return settings


def _deep_update(base: dict, extra: dict) -> None:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
