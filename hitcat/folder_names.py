"""糧倉資料夾命名設定。

公開程式只放通用預設名稱；作者本機的 configs/folder_names.json（不上傳）
可以覆寫成自己糧倉實際使用的資料夾名稱。檔案不存在時使用通用預設。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "folder_names.json"

DEFAULTS: dict[str, Any] = {
    # 放角色單人夾的總夾名稱（不分大小寫；＆ 與 & 視為相同）
    "solo_container_names": ["solo", "characters", "solo&cb", "solo＆cb"],
    # 名稱以這個字開頭、且含 cb 的總夾，也視為單人總夾；null 表示不使用這條規則
    "solo_container_prefix": None,
    # 單人總夾底下不當成角色的分區／雜項（名稱包含這些字）
    "solo_junk_name_markers": ["chibi", "qban", "sticker"],
    # 新角色自動建立資料夾時放進的總夾
    "new_folder_container": "solo",
    # 這些第一層資料夾底下的 CP 夾不算「第一層 CP 夾」
    "non_top_cp_containers": ["other_cp"],
    # 多人 Q 版群像要放的資料夾；null 表示不啟用
    "group_chibi": None,
}


def load_folder_names(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else CONFIG_PATH
    data: dict[str, Any] = {}
    if target.exists():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
    merged = dict(DEFAULTS)
    for key, value in data.items():
        if not key.startswith("_"):
            merged[key] = value
    return merged


FOLDER_NAMES = load_folder_names()
