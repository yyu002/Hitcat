"""現成動漫角色 tagger：不 fine-tune，只推論。"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from hitcat.constants import (
    DEFAULT_CHARACTER_THRESHOLD,
    DEFAULT_CHIBI_THRESHOLD,
    DEFAULT_PERSON_COUNT_THRESHOLD,
    DEFAULT_WD_TAGGER,
    IMAGE_EXTENSIONS,
    KNOWN_SERIES,
    PIXAI_GENERAL_THRESHOLD,
    PIXAI_MODELS,
)
from hitcat.dataset_index import list_images, list_images_deep
from hitcat.io_util import emit_status, load_json, save_json


def predict_tags(
    image_path: Path,
    threshold: float = DEFAULT_CHARACTER_THRESHOLD,
    model_name: str = DEFAULT_WD_TAGGER,
) -> tuple[dict[str, float], dict[str, float]]:
    """回傳 (角色 tag → 分數, 一般 tag → 分數)。第一次會下載公開模型。"""
    if model_name in PIXAI_MODELS:
        from imgutils.tagging import get_pixai_tags

        general, character = get_pixai_tags(
            str(image_path),
            model_name=PIXAI_MODELS[model_name],
            thresholds={"general": PIXAI_GENERAL_THRESHOLD, "character": threshold},
            fmt=("general", "character"),
        )
        chars = {str(n): float(s) for n, s in (character or {}).items() if float(s) >= threshold}
        return chars, {str(n): float(s) for n, s in (general or {}).items()}

    from imgutils.tagging import get_wd14_tags

    _rating, general, character = get_wd14_tags(
        str(image_path),
        model_name=model_name,
        character_threshold=threshold,
    )
    chars = {}
    if isinstance(character, dict):
        chars = {str(name): float(score) for name, score in character.items() if float(score) >= threshold}
    gen = {str(name): float(score) for name, score in general.items()} if isinstance(general, dict) else {}
    return chars, gen


def predict_character_tags(
    image_path: Path,
    threshold: float = DEFAULT_CHARACTER_THRESHOLD,
    model_name: str = DEFAULT_WD_TAGGER,
) -> dict[str, float]:
    """回傳 Danbooru 角色 tag → 分數。"""
    return predict_tags(image_path, threshold=threshold, model_name=model_name)[0]


_COUNT_TAG = re.compile(r"^(\d+)(\+)?(girl|boy)s?$")


def estimate_person_count(
    general_tags: dict[str, float],
    threshold: float = DEFAULT_PERSON_COUNT_THRESHOLD,
) -> tuple[int | None, dict[str, float]]:
    """用 1girl / 2boys / multiple_girls 這類一般 tag 估畫面人數（女 + 男）。

    同一性別取最大的人數；multiple_* 至少算 2。都沒有過門檻就回 None（不知道）。
    回傳 (人數或 None, 採用的 tag → 分數)。
    """
    per_gender: dict[str, int] = {}
    used: dict[str, float] = {}
    for tag, score in general_tags.items():
        if score < threshold:
            continue
        match = _COUNT_TAG.match(tag)
        if match:
            gender, count = match.group(3), int(match.group(1))
        elif tag in ("multiple_girls", "multiple_boys"):
            gender, count = tag.split("_")[1][:-1], 2
        else:
            continue
        per_gender[gender] = max(per_gender.get(gender, 0), count)
        used[tag] = round(float(score), 3)
    if not per_gender:
        return None, used
    return sum(per_gender.values()), used


def is_chibi(general_tags: dict[str, float], threshold: float = DEFAULT_CHIBI_THRESHOLD) -> bool:
    return general_tags.get("chibi", 0.0) >= threshold


def load_tag_map(path: Path) -> dict[str, str]:
    data = load_json(path, {})
    if not isinstance(data, dict):
        return {}
    mapping = data.get("tag_to_solo") if "tag_to_solo" in data else data
    if not isinstance(mapping, dict):
        return {}
    return {str(tag): str(solo) for tag, solo in mapping.items()}


def tags_to_cast(tags: dict[str, float], tag_to_solo: dict[str, str]) -> tuple[list[str], dict[str, float]]:
    """只保留對照表裡有的角色。"""
    scored: dict[str, float] = {}
    for tag, score in tags.items():
        solo = tag_to_solo.get(tag)
        if not solo:
            continue
        scored[solo] = max(score, scored.get(solo, 0.0))
    cast = sorted(scored, key=lambda name: scored[name], reverse=True)
    return cast, scored


def infer_series(cast: list[str], name_to_series: dict[str, str]) -> str | None:
    series_hits = {name_to_series[name] for name in cast if name in name_to_series}
    if len(series_hits) == 1:
        return next(iter(series_hits))
    return None


def build_name_to_series(index_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for series_id in KNOWN_SERIES:
        solos = load_json(index_dir / "characters" / series_id / "solo_folders.json", [])
        if not isinstance(solos, list):
            continue
        for item in solos:
            name = item.get("name") if isinstance(item, dict) else item
            if name:
                mapping.setdefault(str(name), series_id)
    return mapping


def tag_map_filename(model_name: str | None = None) -> str:
    """預設模型用 tag_map.json；其他模型（例如 pixai-v0.9）各用 tag_map.<模型>.json，互不覆蓋。"""
    if not model_name or model_name == DEFAULT_WD_TAGGER:
        return "tag_map.json"
    return f"tag_map.{model_name}.json"


def load_all_tag_maps(index_dir: Path, model_name: str | None = None) -> dict[str, dict[str, str]]:
    maps: dict[str, dict[str, str]] = {}
    for series_id in KNOWN_SERIES:
        path = index_dir / "characters" / series_id / tag_map_filename(model_name)
        mapping = load_tag_map(path)
        if mapping:
            maps[series_id] = mapping
    return maps


def merged_tag_to_solo(maps: dict[str, dict[str, str]]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for mapping in maps.values():
        for tag, solo in mapping.items():
            merged.setdefault(tag, solo)
    return merged


def calibrate_tag_map_for_series(
    series_id: str,
    index_dir: Path,
    max_per_folder: int,
    threshold: float,
    model_name: str,
    status_callback=None,
) -> dict[str, str]:
    """對每個單人夾抽幾張圖，看現成模型最常輸出哪個 tag。不更新模型權重。"""
    series_dir = index_dir / "characters" / series_id
    solos = load_json(series_dir / "solo_folders.json", [])
    if not isinstance(solos, list):
        return {}
    root = Path(load_json(series_dir / "label_map.json", {}).get("root", ""))
    tag_to_solo: dict[str, str] = {}
    solo_to_tag: dict[str, str] = {}
    best_ratio: dict[str, float] = {}

    for item in solos:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        relpath = str(item.get("relpath") or name)
        if not name or not root:
            continue
        folder = root / relpath
        images = list_images(folder) or list_images_deep(folder)
        images = [p for p in images if p.suffix.lower() in IMAGE_EXTENSIONS][:max_per_folder]
        if not images:
            continue
        votes: Counter[str] = Counter()
        for image in images:
            try:
                tags = predict_character_tags(image, threshold=threshold, model_name=model_name)
            except Exception as exc:
                emit_status(f"  略過 {image.name}: {exc}", status_callback)
                continue
            if tags:
                votes[max(tags, key=lambda tag: tags[tag])] += 1
        if not votes:
            emit_status(f"  {series_id}/{name}: 現成模型沒給出角色 tag", status_callback)
            continue
        best_tag, count = votes.most_common(1)[0]
        # 少於一半抽樣圖同意就不採用，避免 1/5 這種亂配
        if count * 2 < len(images):
            emit_status(f"  {series_id}/{name}: 票數不夠（{best_tag} {count}/{len(images)}），不採用", status_callback)
            continue
        # 同一 tag 被兩個單人搶時，給票數比例高的
        ratio = count / len(images)
        holder = tag_to_solo.get(best_tag)
        if holder is not None and best_ratio.get(holder, 0.0) >= ratio:
            emit_status(f"  {series_id}/{name}: {best_tag} 已給 {holder}，不採用", status_callback)
            continue
        if holder is not None:
            solo_to_tag.pop(holder, None)
        tag_to_solo[best_tag] = name
        solo_to_tag[name] = best_tag
        best_ratio[name] = ratio
        emit_status(f"  {name} ← {best_tag}（{count}/{len(images)}）", status_callback)

    # 沒有單人夾、只出現在組夾的角色（例如配角），用 configs/folder_rules.json 手動指定 tag
    manual = load_json(series_dir / "manual_tags.json", {})
    if isinstance(manual, dict):
        for name, tag in manual.items():
            tag_to_solo[str(tag)] = str(name)
            solo_to_tag[str(name)] = str(tag)
            emit_status(f"  {name} ← {tag}（手動指定）", status_callback)

    save_json(
        series_dir / tag_map_filename(model_name),
        {
            "series": series_id,
            "model": model_name,
            "tag_to_solo": tag_to_solo,
            "solo_to_tag": solo_to_tag,
        },
    )
    return tag_to_solo
