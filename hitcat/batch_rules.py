"""第二批規則：同一人別名、缺資料夾自動建、variantA（變體夾）、人工修正清單、多人圖分割。

全部由 configs/routing_rules.json 和 人工修正清單.json 驅動；預演時只回報，不建夾、不存圖。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from hitcat.folder_names import FOLDER_NAMES
from hitcat.io_util import load_json

# 作品 → Danbooru tag 尾巴（判斷「這個沒對照的 tag 屬於哪部作品」）
SERIES_TAG_SUFFIX = {
    "原神": "(genshin_impact)",
    "HSR": "(honkai:_star_rail)",
    "ZZZ": "(zenless_zone_zero)",
}

# CLI 的作品別名
CCIP_SERIES_ALIASES = {
    "原神": "原神", "genshin": "原神", "gsh": "原神",
    "星鐵": "HSR", "星穹鐵道": "HSR", "hsr": "HSR",
    "絕區零": "ZZZ", "zzz": "ZZZ",
}

DEFAULT_NEW_FOLDER_MIN_SCORE = 0.9
DEFAULT_SPLIT_MAX_DIFF = 0.1
DEFAULT_SPLIT_MIN_PERSON_SCORE = 0.5
# 自動分割只處理「設定圖／排排站」這種很多個人的圖，一般雙人插畫不切
DEFAULT_AUTO_SPLIT_MIN_FIGURES = 4
DEFAULT_AUTO_SPLIT_MAX_CAST = 3


def parse_ccip_series(value: str | None) -> list[str] | None:
    """'原神' / '星鐵,原神' / 'all' → 作品 id 清單；all 或空 → None（全部比）。"""
    if not value or value.strip().lower() == "all":
        return None
    out: list[str] = []
    for part in re.split(r"[,|，、 ]+", value.strip()):
        if not part:
            continue
        sid = CCIP_SERIES_ALIASES.get(part.lower(), CCIP_SERIES_ALIASES.get(part, part))
        if sid not in out:
            out.append(sid)
    return out or None


@dataclass
class SeriesRules:
    aliases: dict[str, str] = field(default_factory=dict)  # tag → 角色（同一人，例如 charBAlt → charB）
    same_person_markers: dict[str, list[str]] = field(default_factory=dict)  # 角色 → 檔名關鍵字（同框的另一個自己）
    catalog: dict[str, tuple[str, str]] = field(default_factory=dict)  # tag → (中文名, 地區)
    variants: list[dict[str, Any]] = field(default_factory=list)
    new_folder_min_score: float = DEFAULT_NEW_FOLDER_MIN_SCORE
    new_folder_container: str = str(FOLDER_NAMES["new_folder_container"])
    ignore_tags: set[str] = field(default_factory=set)


def load_rules(path: Path | None) -> dict[str, SeriesRules]:
    data = load_json(Path(path), {}) if path else {}
    rules: dict[str, SeriesRules] = {}
    if not isinstance(data, dict):
        return rules
    for sid, raw in data.items():
        if not isinstance(raw, dict) or sid.startswith("_"):
            continue
        catalog = {}
        for tag, val in (raw.get("catalog") or {}).items():
            if isinstance(val, (list, tuple)) and val:
                catalog[str(tag)] = (str(val[0]), str(val[1]) if len(val) > 1 else "")
        rules[sid] = SeriesRules(
            aliases={str(k): str(v) for k, v in (raw.get("aliases") or {}).items()},
            same_person_markers={str(k): [str(x) for x in v] for k, v in (raw.get("same_person_markers") or {}).items()},
            catalog=catalog,
            variants=[v for v in (raw.get("variant_folders") or []) if isinstance(v, dict) and v.get("name")],
            new_folder_min_score=float(raw.get("new_folder_min_score", DEFAULT_NEW_FOLDER_MIN_SCORE)),
            new_folder_container=str(raw.get("new_folder_container", FOLDER_NAMES["new_folder_container"])),
            ignore_tags={str(t) for t in (raw.get("ignore_tags") or [])},
        )
    return rules


def series_of_tag(tag: str, rules: dict[str, SeriesRules]) -> str | None:
    for sid, r in rules.items():
        if tag in r.catalog or tag in r.aliases:
            return sid
    for sid, suffix in SERIES_TAG_SUFFIX.items():
        if tag.endswith(suffix):
            return sid
    return None


def tag_display_name(tag: str) -> str:
    base = re.sub(r"_\([^)]*\)$", "", tag)
    return base.replace("_", " ").strip() or tag


@dataclass
class FolderPlan:
    series: str
    tag: str
    name: str
    relpath: str
    exists: bool  # 資料夾已在糧倉（只是 tag 對照缺）
    score: float
    listed: bool = True  # 名冊有這個角色；False = 名冊沒有，不建夾、送待確認


def plan_unmapped_tags(
    tags: dict[str, float],
    mapped: dict[str, str],
    rules: dict[str, SeriesRules],
    solo_relpaths_by_series: dict[str, dict[str, str]],
) -> list[FolderPlan]:
    """tagger 很有把握（>= new_folder_min_score）但對照表沒有的角色 → 對到現有夾，或規劃新夾。"""
    plans: list[FolderPlan] = []
    for tag, score in sorted(tags.items(), key=lambda kv: -kv[1]):
        if tag in mapped:
            continue
        sid = series_of_tag(tag, rules)
        if sid is None or sid not in rules:
            continue
        r = rules[sid]
        if tag in r.aliases or tag in r.ignore_tags or score < r.new_folder_min_score:
            continue
        if tag not in r.catalog:
            plans.append(FolderPlan(sid, tag, tag_display_name(tag), "", False, float(score), listed=False))
            continue
        name, region = r.catalog[tag]
        existing = solo_relpaths_by_series.get(sid, {})
        if name in existing:
            plans.append(FolderPlan(sid, tag, name, existing[name], True, float(score)))
            continue
        parts = [r.new_folder_container] + ([region] if region else []) + [name]
        plans.append(FolderPlan(sid, tag, name, "/".join(parts), False, float(score)))
    return plans


def drop_ignored(tags: dict[str, float], rules: dict[str, SeriesRules]) -> dict[str, float]:
    """吉祥物／小怪 tag（例如 boo_tao）不當角色。"""
    ignored = set().union(*(r.ignore_tags for r in rules.values())) if rules else set()
    return {t: s for t, s in tags.items() if t not in ignored}


def apply_aliases(tags: dict[str, float], rules: SeriesRules | None) -> tuple[dict[str, float], list[str]]:
    """別名 tag 換成本尊的 tag 名以外的「角色」：回傳 (alias 角色 → 分數, 命中的 alias tag)。"""
    if rules is None:
        return {}, []
    hits: dict[str, float] = {}
    used: list[str] = []
    for tag, score in tags.items():
        name = rules.aliases.get(tag)
        if name:
            hits[name] = max(score, hits.get(name, 0.0))
            used.append(tag)
    return hits, used


def same_person_extra(
    file_name: str, cast: list[str], alias_tags: list[str], base_tags_present: set[str], rules: SeriesRules | None
) -> int:
    """同框的「另一個自己」要多算幾個人（例如 charB＋charBAlt 算 charB 單人）。"""
    if rules is None:
        return 0
    extra = 0
    for tag in alias_tags:
        name = rules.aliases.get(tag)
        if name in cast and name in base_tags_present:
            extra += 1
    lowered = file_name.lower()
    for name, markers in rules.same_person_markers.items():
        if name in cast and any(m.lower() in lowered for m in markers):
            extra = max(extra, 1)
    return extra


# ---------- 人工修正清單 ----------


@dataclass
class Correction:
    file: str
    dest: str | None
    split: list[str]
    status: str
    note: str = ""


def load_corrections(path: Path | None) -> dict[str, Correction]:
    data = load_json(Path(path), {}) if path else {}
    items = data.get("corrections", []) if isinstance(data, dict) else []
    out: dict[str, Correction] = {}
    for it in items:
        if not isinstance(it, dict) or not it.get("file"):
            continue
        status = str(it.get("status", ""))
        if status not in ("ready", "split"):
            continue
        out[str(it["file"])] = Correction(
            file=str(it["file"]),
            dest=str(it["dest"]) if it.get("dest") else None,
            split=[str(x) for x in (it.get("split") or [])],
            status=status,
            note=str(it.get("note", "")),
        )
    return out


# ---------- variantA（變體夾） ----------


@dataclass
class VariantDecision:
    name: str
    relpath: str
    via: str  # filename | ccip
    detail: dict[str, Any]


def check_variant(
    file_name: str,
    cast: list[str],
    rules: SeriesRules | None,
    root: Path,
    query_feature: Callable[[], Any] | None,
    matcher,
    general_best: float | None = None,
    accept: float = 0.08,
) -> VariantDecision | None:
    """tagger 說是 base（例如 charQ）或什麼都沒認出時：檔名關鍵字 → 比長相 → 都不是就回 None（照原本分）。"""
    if rules is None:
        return None
    for v in rules.variants:
        base = str(v.get("base", ""))
        if cast and cast != [base]:
            continue
        relpath = str(v.get("relpath") or v["name"])
        markers = [str(m) for m in v.get("filename_markers", [])]
        if any(m in file_name for m in markers):
            return VariantDecision(str(v["name"]), relpath, "filename", {"marker": next(m for m in markers if m in file_name)})
        if matcher is None or query_feature is None or not hasattr(matcher, "score_folder"):
            continue
        base_rel = v.get("base_relpath")
        try:
            q = query_feature()
            s_var = matcher.score_folder(q, str(v["name"]), root / relpath)
            s_base = matcher.score_folder(q, base, root / base_rel) if base_rel else None
        except Exception:
            continue
        if s_var is None:
            continue
        margin = float(v.get("ccip_margin", 0.03))
        detail = {"variant": round(s_var, 4), "base": None if s_base is None else round(s_base, 4), "margin": margin}
        ccip_max = float(v.get("ccip_max", 1.0))
        detail["max"] = ccip_max
        if cast == [base]:
            if s_base is not None and s_base - s_var >= margin and s_var <= ccip_max:
                return VariantDecision(str(v["name"]), relpath, "ccip", detail)
        else:
            # 什麼都沒認出：variantA要夠像（過一般門檻），而且比其他所有角色都像
            other = min(x for x in (s_base, general_best) if x is not None) if (s_base is not None or general_best is not None) else None
            detail["general_best"] = None if general_best is None else round(general_best, 4)
            if s_var <= accept and (other is None or other - s_var >= margin):
                return VariantDecision(str(v["name"]), relpath, "ccip", detail)
    return None


# ---------- 多人圖分割 ----------


@dataclass
class SplitCrop:
    index: int
    box: tuple[int, int, int, int]
    person_score: float
    character: str | None
    difference: float | None
    accepted: bool


def detect_people(image) -> list[tuple[tuple[int, int, int, int], float]]:
    from imgutils.detect import detect_person

    return [(tuple(int(v) for v in box), float(score)) for box, _label, score in detect_person(image)]


def plan_split(
    image_path: Path,
    matcher,
    series_ids: list[str],
    names: list[str] | None,
    detector: Callable | None = None,
    max_diff: float = DEFAULT_SPLIT_MAX_DIFF,
    min_person_score: float = DEFAULT_SPLIT_MIN_PERSON_SCORE,
):
    """偵測每個人 → 切下來 → 每塊跟 names（或全部單人夾）比長相。回傳 (PIL 原圖, [SplitCrop])。"""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    boxes = (detector or detect_people)(img)
    crops: list[SplitCrop] = []
    for i, (box, pscore) in enumerate(boxes):
        if pscore < min_person_score:
            continue
        piece = img.crop(box)
        guess = matcher.match_feature(matcher.features(piece), series_ids, names)
        if guess is None:
            crops.append(SplitCrop(i, box, pscore, None, None, False))
            continue
        crops.append(SplitCrop(i, box, pscore, guess.name, round(guess.score, 4), guess.score <= max_diff))
    return img, crops


def crop_file_name(image_path: Path, crop: SplitCrop) -> str:
    return f"{image_path.stem}__split{crop.index}.png"


def save_json_pretty(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
