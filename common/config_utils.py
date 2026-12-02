"""统一配置加载、随机种子固定与路径解析工具（不依赖 PyTorch）。"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """加载实验 config.yaml 配置文件。"""
    path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path.resolve())
    cfg["_project_root"] = str(path.resolve().parent)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    """将相对路径解析为相对于项目根目录的绝对路径。"""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg["_project_root"]) / p


def seed_everything(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch（如已安装）随机种子，确保严格对照。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_file_size_mb(path: str | Path) -> float:
    """返回文件磁盘占用（MB）。"""
    return round(os.path.getsize(path) / (1024 * 1024), 4)
