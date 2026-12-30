"""檔名規則：從檔名認角色（英文／hashtag、日文、中文、暱稱符號），跟看圖結果衝突時以檔名為準。

別名設定：configs/filename_aliases.json
{
  "原神": {
    "characters": {"charK": {"relpath": "solo/regionA/charK", "aliases": ["Dahlia", "charKJa"],
                              "hashtag_only": ["…"]}},
    "absorbs": {"variantA": ["charQ"]},            # 同時命中時，前者吃掉後者（變體夾）
    "cp_sets": {"cpGroupH": [["空", "熒"], ["空", "charY"]]}
  }
}
英文名也會從 tag_map / routing_rules 名冊的 tag 自動推（alhaitham_(genshin_impact) → alhaitham）。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from hitcat.constants import SERIES_PATH_PATTERNS

_INVISIBLE = dict.fromkeys(map(ord, "\ufe0f\ufe0e\u200b\u200c\u200d\u2060\ufeff"), None)
_ASCII_WORD = re.compile(r"^[a-z0-9 .'\-]+$")
# 英文太短或是常見單字的，只認 #hashtag 形式
MIN_ASCII_LEN = 4
DEFAULT_HASHTAG_ONLY = {
    "amber", "mona", "jean", "alice", "nicole", "childe", "wanderer", "gaming", "xiao", "aino", "noelle",
    "dain", "ifa", "ei", "traveler", "signora", "doctor", "knave", "captain", "father", "lady",
}
NON_TAG_WORDS = {"genshin impact", "genshin", "genshinimpact"}


def normalize(text: str) -> str:
    """全形半形、NFC/NFD、大小寫、底線、多重空白都抹平。"""
    s = unicodedata.normalize("NFKC", text or "").translate(_INVISIBLE).casefold()
    s = s.replace("_", " ").replace("\u3000", " ")
    return re.sub(r"\s+", " ", s)


def tag_english(tag: str) -> str | None:
    """alhaitham_(genshin_impact) → alhaitham；raiden_shogun → raiden shogun。"""
    base = re.sub(r"_\([^)]*\)$", "", tag or "").replace("_", " ").strip()
    base = normalize(base)
    if not base or not _ASCII_WORD.match(base) or base in NON_TAG_WORDS:
        return None
    return base


@dataclass(frozen=True)
class FilenameHit:
    name: str
    series: str
    matched: str  # 檔名裡實際命中的字串
    alias: str
    ship: bool = False  # 來自 CP 合稱（例如 mavuitano），代表這是 CP 作品


@dataclass
class _Alias:
    key: str  # normalize 後
    name: str
    series: str
    pattern: re.Pattern
    members: tuple = ()  # CP 合稱：命中時算這幾位


@dataclass
class FilenameIndex:
    aliases: list[_Alias] = field(default_factory=list)
    relpaths: dict[tuple[str, str], str] = field(default_factory=dict)
    absorbs: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    cp_sets: dict[str, dict[frozenset[str], str]] = field(default_factory=dict)

    def relpath(self, series: str, name: str) -> str | None:
        return self.relpaths.get((series, name))


def _ascii_pattern(key: str, hashtag_only: bool) -> re.Pattern:
    words = [re.escape(w) for w in key.split(" ") if w]
    body = r"[\s\-]?".join(words)  # raiden shogun / raidenshogun / raiden-shogun
    prefix = r"#\s?" if hashtag_only else r"(?<![a-z0-9])"
    return re.compile(prefix + "(" + body + ")" + r"(?![a-z0-9])")


def _make_alias(raw: str, name: str, series: str, hashtag_only: set[str], allow_short: bool) -> _Alias | None:
    key = normalize(raw).strip().lstrip("#").strip()
    if not key:
        return None
    if _ASCII_WORD.match(key):
        compact = key.replace(" ", "")
        if len(compact) < 3:
            return None
        only = key in hashtag_only or compact in hashtag_only or len(compact) < MIN_ASCII_LEN
        return _Alias(key, name, series, _ascii_pattern(key, only))
    # 中日文／符號：子字串比對；單一個字（空、熒）太容易誤中，除非設定 allow_short
    if len(key) < 2 and not allow_short and not _is_symbol(key):
        return None
    return _Alias(key, name, series, re.compile("(" + re.escape(key) + ")"))


def _is_symbol(key: str) -> bool:
    return all(unicodedata.category(ch).startswith("S") for ch in key)


def build_filename_index(
    config: dict[str, Any] | None,
    tag_maps: dict[str, dict[str, str]] | None = None,
    catalogs: dict[str, dict[str, Any]] | None = None,
    known_names: dict[str, Iterable[str]] | None = None,
) -> FilenameIndex:
    """config：filename_aliases.json；tag_maps：{series: {tag: 角色}}；catalogs：{series: {tag: [角色, 地區]}}。
    known_names：{series: 有資料夾的角色名}，tag 自動推的英文名只收這些角色。"""
    index = FilenameIndex()
    seen: set[tuple[str, str]] = set()

    def add(raw: str, name: str, series: str, only: set[str], allow_short: bool = False) -> None:
        alias = _make_alias(raw, name, series, only, allow_short)
        if alias is None or (alias.key, name) in seen:
            return
        seen.add((alias.key, name))
        index.aliases.append(alias)

    for series, block in (config or {}).items():
        if not isinstance(block, dict):
            continue
        only_global = {normalize(w).lstrip("#") for w in block.get("hashtag_only", [])} | DEFAULT_HASHTAG_ONLY
        for name, spec in (block.get("characters") or {}).items():
            spec = spec if isinstance(spec, dict) else {"aliases": spec}
            if spec.get("relpath"):
                index.relpaths[(series, name)] = str(spec["relpath"]).replace("\\", "/")
            only = only_global | {normalize(w).lstrip("#") for w in spec.get("hashtag_only", [])}
            add(name, name, series, only)
            for raw in spec.get("aliases", []):
                add(str(raw), name, series, only)
            for raw in spec.get("short_aliases", []):
                add(str(raw), name, series, only, allow_short=True)
        for raw, members in (block.get("ships") or {}).items():
            members = [str(m) for m in members]
            if len(set(members)) < 2:
                continue
            alias = _make_alias(str(raw), members[0], series, set(), False)
            if alias is not None and (alias.key, "ship") not in seen:
                seen.add((alias.key, "ship"))
                alias.members = tuple(dict.fromkeys(members))
                index.aliases.append(alias)
        index.absorbs[series] = {k: set(v) for k, v in (block.get("absorbs") or {}).items()}
        cp: dict[frozenset[str], str] = {}
        for folder, sets in (block.get("cp_sets") or {}).items():
            for members in sets:
                if len(set(members)) >= 2:
                    cp.setdefault(frozenset(members), folder)
        index.cp_sets[series] = cp

    for series, mapping in (tag_maps or {}).items():
        allowed = set((known_names or {}).get(series, mapping.values()))
        only = DEFAULT_HASHTAG_ONLY | {normalize(w).lstrip("#") for w in ((config or {}).get(series) or {}).get("hashtag_only", [])}
        for tag, name in mapping.items():
            eng = tag_english(tag)
            if eng and name in allowed:
                add(eng, name, series, only)
    for series, catalog in (catalogs or {}).items():
        allowed = set((known_names or {}).get(series, []))
        only = DEFAULT_HASHTAG_ONLY | {normalize(w).lstrip("#") for w in ((config or {}).get(series) or {}).get("hashtag_only", [])}
        for tag, value in catalog.items():
            name = value[0] if isinstance(value, (list, tuple)) and value else value
            eng = tag_english(tag)
            if eng and isinstance(name, str) and (not allowed or name in allowed):
                add(eng, name, series, only)
    # 長的別名先比，命中範圍被長別名蓋住的短別名不算（例：charB vs 寧娜）
    index.aliases.sort(key=lambda a: len(a.key), reverse=True)
    return index


def load_filename_index(path: Path | None, **kw) -> FilenameIndex | None:
    if path is None or not Path(path).exists():
        return build_filename_index({}, **kw) if kw else None
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return build_filename_index(config, **kw)


_SERIES_REGEXES = {sid: re.compile(pat, re.IGNORECASE) for sid, pat in SERIES_PATH_PATTERNS.items()}
_PAIR_SUFFIX_RE = re.compile(r"(?:\s*\(\d+\)|[_\-\s]+\d+)$")
_GENERIC_PAIR_PREFIX = re.compile(r"^(?:example__|img[_\-]|pxl[_\-]|screenshot|\d+)$", re.IGNORECASE)


def infer_series_from_filename(file_name: str) -> str | None:
    """從檔名裡的遊戲關鍵字／hashtag 推論作品。同時命中多個作品或沒命中時回傳 None。"""
    stem = Path(file_name).stem if "." in file_name else file_name
    text = normalize(stem)
    matched = [sid for sid, rx in _SERIES_REGEXES.items() if rx.search(text)]
    return matched[0] if len(matched) == 1 else None


def pair_group_key(file_name: str) -> str | None:
    """把同作者／同貼文的連號檔名（例如 foo.jpg 與 foo (1).jpg）歸到同一個群組鍵。
    通用檔名（example__...、純數字、太短）回傳 None，避免誤配對。"""
    stem = Path(file_name).stem if "." in file_name else file_name
    base = normalize(stem).strip()
    while True:
        trimmed = _PAIR_SUFFIX_RE.sub("", base).strip()
        if trimmed == base:
            break
        base = trimmed
    if len(base) < 8 or _GENERIC_PAIR_PREFIX.match(base) or base.isdigit():
        return None
    return base


def match_filename_detail(file_name: str, index: FilenameIndex | None) -> tuple[list[FilenameHit], list[str]]:
    """回傳 (命中清單, 命中的作品清單)。跨作品同名或同時出現多作品角色時保留全部命中，
    若檔名本身有明確單一遊戲關鍵字則自動只留該作品。"""
    if index is None:
        return [], []
    stem = Path(file_name).stem if "." in file_name else file_name
    text = normalize(stem)
    taken_by_series: dict[str, list[tuple[int, int]]] = {}
    hits: list[FilenameHit] = []
    names: set[tuple[str, str]] = set()
    for alias in index.aliases:
        taken = taken_by_series.setdefault(alias.series, [])
        for m in alias.pattern.finditer(text):
            s, e = m.span(1)
            if any(s >= ts and e <= te for ts, te in taken):
                continue
            taken.append((s, e))
            matched = m.group(0).strip()
            if not matched.startswith("#") and m.start(0) > 0 and text[m.start(0) - 1] == "#":
                matched = "#" + matched
            for member in (alias.members or (alias.name,)):
                if (alias.series, member) not in names:
                    names.add((alias.series, member))
                    hits.append(FilenameHit(member, alias.series, matched, alias.key, bool(alias.members)))
                elif alias.members:
                    hits = [
                        FilenameHit(h.name, h.series, h.matched, h.alias, True)
                        if (h.series == alias.series and h.name == member)
                        else h
                        for h in hits
                    ]
    # 變體夾吃掉本尊（🍆 + charQJa → 只算variantA，只在同一作品內作用）
    out: list[FilenameHit] = []
    for h in hits:
        eaten = any(
            o.series == h.series and h.name in index.absorbs.get(o.series, {}).get(o.name, set())
            for o in hits
            if o is not h
        )
        if not eaten:
            out.append(h)
    matched_series = list(dict.fromkeys(h.series for h in out))
    if len(matched_series) > 1:
        fn_series = infer_series_from_filename(file_name)
        if fn_series in matched_series:
            out = [h for h in out if h.series == fn_series]
            matched_series = [fn_series]
    return out, matched_series


def match_filename(file_name: str, index: FilenameIndex | None) -> list[FilenameHit]:
    """回傳檔名裡命中的角色（同一角色只留第一個命中）。只看主檔名，不看副檔名。"""
    out, matched_series = match_filename_detail(file_name, index)
    if len(matched_series) > 1:
        sid = out[0].series
        out = [h for h in out if h.series == sid]
    return out


def minor_figures_only(boxes: list[tuple[tuple[int, int, int, int], float]], ratio: float = 1 / 3,
                       min_score: float = 0.3) -> tuple[bool, dict[str, Any]]:
    """配角規則：最大的人物框是主角，其他每個框面積都 < 主角 × ratio 才算配角。回傳 (成立?, 細節)。"""
    kept = sorted(
        ((max(0, b[2] - b[0]) * max(0, b[3] - b[1]), tuple(int(v) for v in b)) for b, sc in boxes if sc >= min_score),
        reverse=True,
    )
    areas = [a for a, _b in kept]
    detail: dict[str, Any] = {"boxes": len(areas), "ratio": round(ratio, 4)}
    if not areas or areas[0] <= 0:
        detail["why"] = "偵測不到人物框"
        return False, detail
    main = areas[0]
    detail["main_box"] = list(kept[0][1])
    others = [a / main for a in areas[1:]]
    detail["others_vs_main"] = [round(x, 3) for x in others]
    ok = all(x < ratio for x in others)
    detail["why"] = "其他人物都小於主角的 1/3" if ok else "有配角面積 ≥ 主角的 1/3"
    return ok, detail
