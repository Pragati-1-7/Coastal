"""Config loading. Paths in config.yaml are resolved relative to the config file."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """dict with attribute access and path resolution helpers."""

    def __init__(self, data: dict[str, Any], base: Path):
        super().__init__(data)
        self.base = base

    def path(self, value: str | os.PathLike) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.base / p).resolve()

    def camera(self, cam_id: str) -> dict[str, Any]:
        for cam in self["cameras"]:
            if cam["id"] == cam_id:
                return cam
        raise KeyError(f"Unknown camera id: {cam_id}")


def load_config(path: str | os.PathLike | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("PLASTIFY_CONFIG", ROOT / "config.yaml")).resolve()
    with open(cfg_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = Config(data, cfg_path.parent)
    # allow env override for ollama host (e.g. a shared GPU box)
    if os.environ.get("OLLAMA_HOST"):
        cfg["models"]["ollama_host"] = os.environ["OLLAMA_HOST"]
    return cfg
