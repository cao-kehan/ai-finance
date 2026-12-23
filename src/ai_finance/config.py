"""配置加载：统一读取 config.yml，避免代码里出现魔法数字。"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@functools.lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取并缓存配置文件。

    相对路径以项目根目录为基准，方便从任意工作目录运行脚本。
    """
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yml"
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def data_dir(kind: str = "raw") -> Path:
    """返回 data/<kind> 的绝对路径，并确保目录存在。"""
    p = PROJECT_ROOT / "data" / kind
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir() -> Path:
    cfg = load_config()
    p = PROJECT_ROOT / cfg["output"]["reports_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p
