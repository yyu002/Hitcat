"""依出演集合決定單人、完全符合的 CP，或待確認。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hitcat.constants import REVIEW_FOLDER


@dataclass(frozen=True)
class RouteDecision:
    kind: str  # solo | cp | review
    folder_name: str
    reason: str
    dest_relpath: str = ""

    def __post_init__(self) -> None:
        if not self.dest_relpath:
            object.__setattr__(self, "dest_relpath", self.folder_name)


def _cp_members_and_relpath(value: Any, folder_name: str) -> tuple[list[str], str]:
    if isinstance(value, dict):
        members = [str(item) for item in value.get("members", [])]
        relpath = str(value.get("relpath") or folder_name)
        return members, relpath
    if isinstance(value, list):
        return [str(item) for item in value], folder_name
    return [], folder_name


def build_cp_lookup(cp_map: dict[str, Any]) -> dict[frozenset[str], str]:
    """出演集合 → CP 資料夾名。同一集合多個夾時保留先寫入的。"""
    lookup: dict[frozenset[str], str] = {}
    for folder_name, raw in cp_map.items():
        members, _relpath = _cp_members_and_relpath(raw, folder_name)
        key = frozenset(members)
        if len(key) < 2:
            continue
        lookup.setdefault(key, folder_name)
    return lookup


def build_dest_relpaths(solo_folders: Any, cp_map: dict[str, Any] | None = None) -> dict[str, str]:
    """資料夾顯示名 → 相對糧倉路徑。"""
    paths: dict[str, str] = {}
    if isinstance(solo_folders, list):
        for item in solo_folders:
            if isinstance(item, str):
                paths[item] = item
            elif isinstance(item, dict) and item.get("name"):
                name = str(item["name"])
                paths[name] = str(item.get("relpath") or name)
    elif isinstance(solo_folders, dict):
        paths.update({str(k): str(v) for k, v in solo_folders.items()})
    for folder_name, raw in (cp_map or {}).items():
        _members, relpath = _cp_members_and_relpath(raw, folder_name)
        paths.setdefault(folder_name, relpath)
    return paths


PERSON_GUARD_KINDS = ("solo", "chibi", "cp")


def person_guard_reason(cast_size: int, person_count: int | None, no_humans: bool) -> str | None:
    """畫面人數跟認出的角色數對不起來時，回傳不能歸檔的原因；沒問題回 None。"""
    if cast_size and no_humans and person_count is None:
        return "畫面人數無法判斷（tagger 判定沒有人物，卻認出角色）"
    if person_count is not None and person_count > cast_size:
        return f"畫面人數比認出的角色多（約 {person_count} 人，只認出 {cast_size} 位）"
    return None


def apply_person_guard(
    decision: RouteDecision,
    cast: list[str],
    guard_reason: str | None,
    catch_all_folders: dict[str, str] | None = None,
    review_folder: str = REVIEW_FOLDER,
) -> RouteDecision:
    """人數對不上就不進單人／Q 版／CP 夾；有總收容夾的角色仍可進總收容夾，否則待確認。"""
    if guard_reason is None or decision.kind not in PERSON_GUARD_KINDS:
        return decision
    for name in dict.fromkeys(cast):
        if name in (catch_all_folders or {}):
            return RouteDecision("catch_all", name, f"{guard_reason}；先放{name}總夾", catch_all_folders[name])
    return RouteDecision("review", review_folder, guard_reason, review_folder)


def route_cast(
    cast: list[str],
    solo_folders: set[str],
    cp_lookup: dict[frozenset[str], str],
    review_folder: str = REVIEW_FOLDER,
    dest_relpaths: dict[str, str] | None = None,
    chibi_folders: dict[str, str] | None = None,
    is_chibi: bool = False,
    catch_all_folders: dict[str, str] | None = None,
) -> RouteDecision:
    """單人（Q 版優先進 Q 版夾）→ 完全符合的 CP → 有總收容夾的角色 → 待確認。"""
    unique = list(dict.fromkeys(cast))
    relpaths = dest_relpaths or {}
    chibi = chibi_folders or {}
    catch_all = catch_all_folders or {}
    if not unique:
        return RouteDecision("review", review_folder, "沒有通過門檻的角色", review_folder)

    if len(unique) == 1:
        name = unique[0]
        if is_chibi and name in chibi:
            return RouteDecision("chibi", name, "單人 Q 版且有 Q 版資料夾", chibi[name])
        if name in solo_folders:
            return RouteDecision("solo", name, "單人且有對應資料夾", relpaths.get(name, name))
    else:
        folder = cp_lookup.get(frozenset(unique))
        if folder is not None:
            return RouteDecision("cp", folder, "出演完全符合已知 CP", relpaths.get(folder, folder))

    for name in unique:
        if name in catch_all:
            return RouteDecision("catch_all", name, f"有{name}但沒有更細的資料夾", catch_all[name])

    if len(unique) == 1:
        return RouteDecision("review", review_folder, "單人但沒有該角色資料夾", review_folder)
    return RouteDecision("review", review_folder, "多人但沒有完全符合的 CP 資料夾", review_folder)
