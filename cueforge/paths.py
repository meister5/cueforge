"""Where CueForge keeps its data (model, analysis cache, settings)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from platformdirs import user_data_dir

from . import APP_NAME


def data_dir() -> Path:
    override = os.environ.get("CUEFORGE_DATA_DIR")
    p = Path(override) if override else Path(user_data_dir(APP_NAME, appauthor=False))
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = data_dir() / "analysis"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def bundled_dir() -> Path:
    """Directory containing files shipped next to the code (assets, bundled model in frozen builds)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent


def assets_dir() -> Path:
    if getattr(sys, "frozen", False):
        return bundled_dir() / "cueforge" / "assets"
    return Path(__file__).resolve().parent / "assets"
