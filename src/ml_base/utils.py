from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


@dataclass(frozen=True)
class Paths:
    raw_csv: Path
    processed_parquet: Path
    model_dir: Path
    model_path: Path


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def ensure_dirs(paths: Paths) -> None:
    paths.model_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_parquet.parent.mkdir(parents=True, exist_ok=True)


def to_paths(cfg: dict[str, Any]) -> Paths:
    p = cfg["paths"]
    return Paths(
        raw_csv=Path(p["raw_csv"]),
        processed_parquet=Path(p["processed_parquet"]),
        model_dir=Path(p["model_dir"]),
        model_path=Path(p["model_path"]),
    )
