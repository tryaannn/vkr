"""Pemuatan konfigurasi dan penyambungan ke repositori proyek Deep Learning."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"
OUTPUT_DIR = HERE / "outputs"


def load_settings(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("dl_repo", "checkpoint", "dataset_dir"):
        cfg[key] = (HERE / cfg[key]).resolve()
    return cfg


def attach_dl_repo(cfg: dict[str, Any] | None = None) -> Path:
    """Tambahkan repo DL ke sys.path agar `src.models`, `src.transforms` dapat diimpor ulang."""
    cfg = cfg or load_settings()
    repo = Path(cfg["dl_repo"])
    if not (repo / "src" / "models").is_dir():
        raise FileNotFoundError(f"Repo Deep Learning tidak ditemukan: {repo}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo
