"""日誌、目的路徑、狀態輸出。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional


StatusCallback = Optional[Callable[[str], None]]


def emit_status(message: str, status_callback: StatusCallback = None) -> None:
    if status_callback is not None:
        status_callback(message)
    else:
        print(message)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return default


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_log(log_file: Path) -> dict[str, Any]:
    data = load_json(log_file, {})
    return data if isinstance(data, dict) else {}


def save_log(log_data: dict[str, Any], log_file: Path) -> None:
    save_json(log_file, log_data)


def unique_destination(directory: Path, source_path: Path) -> Path:
    """在 directory 底下放 source 的檔名，撞名就加 _1、_2。"""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source_path.name
    if not destination.exists():
        return destination
    counter = 1
    while True:
        candidate = directory / f"{source_path.stem}_{counter}{source_path.suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def long_path(path) -> str:
    """Windows 沒開長路徑時，超過 260 字元的路徑要加 \\?\ 前綴才搬得動。"""
    import os
    text = str(path)
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    text = os.path.abspath(text)
    if len(text) >= 240:
        return "\\\\?\\" + text
    return text
