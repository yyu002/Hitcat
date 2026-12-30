"""讀 series_roots.json。"""

from __future__ import annotations

import json
from pathlib import Path

from hitcat.constants import SERIES_IDS


def load_series_roots(path: Path) -> dict[str, Path]:
    data = json.loads(path.read_text(encoding="utf-8"))
    roots: dict[str, Path] = {}
    for key, value in data.items():
        if key not in SERIES_IDS:
            raise SystemExit(f"series_roots 出現未知作品: {key}，允許 {SERIES_IDS}")
        roots[key] = Path(value)
        if not roots[key].is_dir():
            raise SystemExit(f"找不到資料夾: {key} -> {roots[key]}")
    return roots
