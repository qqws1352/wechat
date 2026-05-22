"""
配置管理模块 - 加载和提供对 config.yaml 的访问。
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict


# 项目根目录（config.py 位于 src/utils/，向上两级即为项目根）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_project_root() -> Path:
    """返回项目根目录的绝对路径。"""
    return _PROJECT_ROOT


def load_config(config_path: str = None) -> Dict[str, Any]:
    """加载 YAML 配置文件并返回字典。

    Args:
        config_path: 配置文件路径，默认使用项目根目录下的 config.yaml

    Returns:
        配置字典
    """
    if config_path is None:
        config_path = _PROJECT_ROOT / "config.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 将所有相对路径转为绝对路径
    _resolve_paths(config, _PROJECT_ROOT)
    return config


def _resolve_paths(config: Dict, root: Path) -> None:
    """递归地将配置中以 '_dir' 结尾的值转为绝对路径。"""
    for key, value in config.items():
        if isinstance(value, dict):
            _resolve_paths(value, root)
        elif isinstance(value, str) and key.endswith("_dir"):
            p = Path(value)
            if not p.is_absolute():
                config[key] = str(root / p)


# 模块级缓存
_config_cache: Dict[str, Any] = None


def get_config(reload: bool = False) -> Dict[str, Any]:
    """获取配置（带缓存）。

    Args:
        reload: 是否强制重新加载

    Returns:
        配置字典
    """
    global _config_cache
    if _config_cache is None or reload:
        _config_cache = load_config()
    return _config_cache
