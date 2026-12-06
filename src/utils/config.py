"""
Загрузка и валидация конфига проекта из YAML.

Использование:
    from src.utils.config import load_config
    cfg = load_config("configs/baseline.yaml")
    print(cfg.data.tile_size)
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml


def _dict_to_namespace(d: dict) -> SimpleNamespace:
    """Рекурсивно превращает вложенный dict в SimpleNamespace,
    чтобы обращаться к параметрам как cfg.data.tile_size, а не cfg['data']['tile_size']."""
    ns = SimpleNamespace()
    for key, value in d.items():
        if isinstance(value, dict):
            value = _dict_to_namespace(value)
        setattr(ns, key, value)
    return ns


def load_config(path: str | Path) -> SimpleNamespace:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Конфиг не найден: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = _dict_to_namespace(raw)

    # Минимальная валидация самых критичных полей
    required_top_level = ["paths", "data", "model", "train", "inference"]
    for section in required_top_level:
        if not hasattr(cfg, section):
            raise ValueError(f"В конфиге отсутствует обязательная секция: {section}")

    return cfg


if __name__ == "__main__":
    cfg = load_config("configs/baseline.yaml")
    print("Конфиг загружен успешно.")
    print("tile_size =", cfg.data.tile_size)
    print("encoder_name =", cfg.model.encoder_name)
