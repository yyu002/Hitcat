"""從糧倉資料夾建立作品／角色訓練索引。不搬檔。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from hitcat.constants import (
    CP_SEPARATORS,
    IMAGE_EXTENSIONS,
    KNOWN_SERIES,
    SOLO_CONTAINER_NAMES,
    SOLO_CONTAINER_PREFIX,
    SOLO_JUNK_NAME_MARKERS,
    SUSPECT_FOLDER_NAMES,
)
from hitcat.io_util import save_json

SKIP_TRAIN_REASONS = {
    "名稱像待確認／雜項",
    "沒有圖片",
    "第一層沒有圖片",
    "名稱像 CP 但拆不出已知單人",
    "單人總夾，角色在內層",
    "分區夾，角色在內層",
    "單人總夾裡的雜項／Q 版",
    "組夾拆不出已知單人",
    "分區夾本身也有圖，不當作角色",
}


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def list_images(folder: Path) -> list[Path]:
    try:
        return sorted(path for path in folder.iterdir() if is_image_file(path))
    except OSError:
        return []


def list_images_deep(folder: Path) -> list[Path]:
    try:
        return sorted(path for path in folder.rglob("*") if is_image_file(path))
    except OSError:
        return []


def is_suspect_folder_name(name: str) -> bool:
    return name.strip().lower() in SUSPECT_FOLDER_NAMES


def is_solo_container_name(name: str) -> bool:
    normalized = name.strip().lower().replace("＆", "&").replace(" ", "")
    if normalized in SOLO_CONTAINER_NAMES:
        return True
    prefix = SOLO_CONTAINER_PREFIX
    return bool(prefix) and normalized.startswith(str(prefix).strip().lower()) and "cb" in normalized


def is_junk_under_solo(name: str) -> bool:
    if is_suspect_folder_name(name):
        return True
    lowered = name.strip().lower().replace("＆", "&")
    return any(marker in lowered for marker in SOLO_JUNK_NAME_MARKERS)


def _separator_regex() -> re.Pattern[str]:
    escaped = [re.escape(sep) for sep in sorted(set(CP_SEPARATORS), key=len, reverse=True)]
    return re.compile("|".join(escaped))


def parse_cp_members(folder_name: str, solo_names: list[str]) -> list[str] | None:
    """若 folder_name 能完整拆成兩個以上已知單人名，回傳成員（出現順序）。"""
    solos = sorted({name for name in solo_names if name}, key=len, reverse=True)
    if not solos:
        return None

    sep = _separator_regex()

    def walk(remaining: str, acc: list[str]) -> list[str] | None:
        text = remaining.strip()
        if not text:
            return acc if len(acc) >= 2 else None
        if acc:
            match = sep.match(text)
            if match:
                text = text[match.end() :].strip()
                if not text:
                    return None
        for name in solos:
            if text.startswith(name):
                found = walk(text[len(name) :], acc + [name])
                if found is not None:
                    return found
        return None

    return walk(folder_name.strip(), [])


def looks_like_cp_name(folder_name: str) -> bool:
    return bool(_separator_regex().search(folder_name))


def name_aliases(name: str) -> list[str]:
    """資料夾名與括號內外別名，例如 charN(別名N) → charN(別名N)、別名N、charN。"""
    aliases = [name]
    for match in re.finditer(r"[\(（]([^)）]+)[\)）]", name):
        inner = match.group(1).strip()
        if inner:
            aliases.append(inner)
        outer = (name[: match.start()] + name[match.end() :]).strip()
        if outer:
            aliases.append(outer)
    return list(dict.fromkeys(a for a in aliases if a))


def match_members_in_text(text: str, solo_names: list[str]) -> list[str] | None:
    """用最長別名去組夾名稱裡找兩個以上已知單人。不必把整串名稱吃完。"""
    pairs: list[tuple[str, str]] = []
    for canonical in solo_names:
        for alias in name_aliases(canonical):
            pairs.append((alias, canonical))
    pairs.sort(key=lambda item: len(item[0]), reverse=True)

    covered = [False] * len(text)
    hits: list[tuple[int, str]] = []
    used: set[str] = set()
    for alias, canonical in pairs:
        if canonical in used:
            continue
        start = 0
        while True:
            idx = text.find(alias, start)
            if idx < 0:
                break
            span = range(idx, idx + len(alias))
            if not any(covered[i] for i in span):
                for i in span:
                    covered[i] = True
                hits.append((idx, canonical))
                used.add(canonical)
                break
            start = idx + 1
    hits.sort(key=lambda item: item[0])
    found = [name for _idx, name in hits]
    return found if len(found) >= 2 else None


def match_one_token(token: str, solo_names: list[str]) -> str | None:
    """把括號名單裡的一個名字對到單人夾。"""
    token = token.strip()
    if not token:
        return None
    for canonical in solo_names:
        aliases = name_aliases(canonical)
        if token == canonical or token in aliases:
            return canonical
    hits: list[tuple[int, str]] = []
    for canonical in solo_names:
        for alias in name_aliases(canonical):
            if alias in token or token in alias:
                hits.append((len(alias), canonical))
    if not hits:
        return None
    hits.sort(key=lambda item: item[0], reverse=True)
    best_len = hits[0][0]
    canons = {name for length, name in hits if length == best_len}
    if len(canons) == 1:
        return hits[0][1]
    return None


_ROSTER_SPLIT = re.compile(r"[_+\-–—&＆、,，/／]+")


def parse_parenthetical_roster(
    folder_name: str, solo_names: list[str]
) -> tuple[list[str], list[str]] | None:
    """讀夾名最後一組括號，例如 (char_ad_char_ae) 或 (char_ac_char_af_charAe)。"""
    matches = list(re.finditer(r"[\(（]([^)）]+)[\)）]", folder_name))
    if not matches:
        return None
    raw = matches[-1].group(1).strip()
    tokens = [part.strip() for part in _ROSTER_SPLIT.split(raw) if part.strip()]
    if len(tokens) < 2:
        return None
    resolved: list[str] = []
    unresolved: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        canonical = match_one_token(token, solo_names)
        if canonical is None:
            unresolved.append(token)
            continue
        if canonical not in seen:
            resolved.append(canonical)
            seen.add(canonical)
    if len(resolved) < 2:
        return None
    return resolved, unresolved


def resolve_members(
    folder_name: str, solo_names: list[str]
) -> tuple[list[str] | None, list[str]]:
    roster = parse_parenthetical_roster(folder_name, solo_names)
    if roster is not None:
        return roster[0], roster[1]
    members = parse_cp_members(folder_name, [n for n in solo_names if n != folder_name])
    if members:
        return members, []
    found = match_members_in_text(folder_name, solo_names)
    if found:
        return found, []
    return None, []


@dataclass
class FolderRecord:
    name: str
    path: Path
    images: list[Path]
    relpath: str = ""
    kind: str = "solo"
    suspect_reason: str | None = None
    members: list[str] | None = None
    from_rule: bool = False


@dataclass
class SeriesIndex:
    series_id: str
    root: Path
    characters: list[str]
    label_to_id: dict[str, int]
    cp_map: dict[str, dict[str, object]]
    folders: list[FolderRecord] = field(default_factory=list)
    suspects: list[dict[str, str | int]] = field(default_factory=list)
    chibi_folders: dict[str, str] = field(default_factory=dict)
    catch_all_folders: dict[str, str] = field(default_factory=dict)
    manual_tags: dict[str, str] = field(default_factory=dict)


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _suspect_item(record: FolderRecord) -> dict[str, str | int]:
    return {
        "folder": record.name,
        "path": str(record.path),
        "relpath": record.relpath,
        "reason": record.suspect_reason or "",
        "image_count": len(record.images),
    }


def collect_solo_leaves(container: Path, root: Path) -> tuple[list[FolderRecord], list[FolderRecord]]:
    """單人總夾：下一層多半是分區；再下一層才是角色。角色夾底下的 AI／子夾圖仍算該角色。"""
    leaves: list[FolderRecord] = []
    suspects: list[FolderRecord] = []

    try:
        level1 = sorted([p for p in container.iterdir() if p.is_dir()], key=lambda p: p.name)
    except OSError:
        return leaves, suspects

    for first in level1:
        if is_junk_under_solo(first.name):
            suspects.append(
                FolderRecord(
                    name=first.name,
                    path=first,
                    images=list_images_deep(first),
                    relpath=_rel(root, first),
                    kind="skip",
                    suspect_reason="單人總夾裡的雜項／Q 版",
                )
            )
            continue
        try:
            level2 = sorted([p for p in first.iterdir() if p.is_dir()], key=lambda p: p.name)
        except OSError:
            continue
        direct = list_images(first)
        if not level2:
            if not direct:
                suspects.append(
                    FolderRecord(
                        name=first.name,
                        path=first,
                        images=[],
                        relpath=_rel(root, first),
                        kind="skip",
                        suspect_reason="沒有圖片",
                    )
                )
                continue
            leaves.append(
                FolderRecord(
                    name=first.name,
                    path=first,
                    images=direct,
                    relpath=_rel(root, first),
                    kind="solo",
                )
            )
            continue
        if direct:
            suspects.append(
                FolderRecord(
                    name=first.name,
                    path=first,
                    images=direct,
                    relpath=_rel(root, first),
                    kind="skip",
                    suspect_reason="分區夾本身也有圖，不當作角色",
                )
            )
        for character_dir in level2:
            if is_junk_under_solo(character_dir.name):
                suspects.append(
                    FolderRecord(
                        name=character_dir.name,
                        path=character_dir,
                        images=list_images_deep(character_dir),
                        relpath=_rel(root, character_dir),
                        kind="skip",
                        suspect_reason="單人總夾裡的雜項／Q 版",
                    )
                )
                continue
            images = list_images_deep(character_dir)
            if not images:
                suspects.append(
                    FolderRecord(
                        name=character_dir.name,
                        path=character_dir,
                        images=[],
                        relpath=_rel(root, character_dir),
                        kind="skip",
                        suspect_reason="沒有圖片",
                    )
                )
                continue
            leaves.append(
                FolderRecord(
                    name=character_dir.name,
                    path=character_dir,
                    images=images,
                    relpath=_rel(root, character_dir),
                    kind="solo",
                )
            )
    return leaves, suspects


def records_from_folder_rule(hub: Path, root: Path, rule: dict) -> tuple[list[FolderRecord], dict[str, str], dict[str, str]]:
    """特殊規則夾（例如「catchAllA」）：照設定把子夾當單人／Q版／CP／略過，子子夾算進上一層。

    回傳 (紀錄, Q版目標 {角色: relpath}, 總收容夾 {角色: relpath})。
    """
    character = str(rule["character"])
    solo_name = rule.get("solo")
    chibi_name = rule.get("chibi")
    cp_rules: dict[str, list[str]] = {str(k): [str(m) for m in v] for k, v in (rule.get("cp") or {}).items()}
    skip_rules: dict[str, str] = {str(k): str(v) for k, v in (rule.get("skip") or {}).items()}

    records: list[FolderRecord] = []
    chibi: dict[str, str] = {}
    hub_rel = _rel(root, hub)

    # 最外層散圖：多人或不屬於任何子夾規則的圖，不拿來對照，但分類時當總收容夾
    records.append(
        FolderRecord(name=hub.name, path=hub, images=list_images(hub), relpath=hub_rel, kind="skip", from_rule=True)
    )

    try:
        subdirs = sorted([p for p in hub.iterdir() if p.is_dir()], key=lambda p: p.name)
    except OSError:
        subdirs = []
    for sub in subdirs:
        images = list_images_deep(sub)
        rel = _rel(root, sub)
        if sub.name == solo_name:
            records.append(FolderRecord(name=character, path=sub, images=images, relpath=rel, kind="solo", from_rule=True))
        elif sub.name == chibi_name:
            records.append(
                FolderRecord(name=sub.name, path=sub, images=images, relpath=rel, kind="chibi", members=[character], from_rule=True)
            )
            chibi[character] = rel
        elif sub.name in cp_rules:
            records.append(
                FolderRecord(name=sub.name, path=sub, images=images, relpath=rel, kind="cp", members=cp_rules[sub.name], from_rule=True)
            )
        elif sub.name in skip_rules:
            records.append(FolderRecord(name=sub.name, path=sub, images=images, relpath=rel, kind="skip", from_rule=True))
        else:
            records.append(
                FolderRecord(
                    name=sub.name,
                    path=sub,
                    images=images,
                    relpath=rel,
                    kind="skip",
                    suspect_reason="規則夾裡沒寫到的子夾",
                    from_rule=True,
                )
            )
    return records, chibi, {character: hub_rel}


def index_series_root(
    series_id: str,
    root: Path,
    min_images_warn: int = 3,
    folder_rules: dict | None = None,
) -> SeriesIndex:
    """單人來自「solo」最內層；其餘第一層當組／CP。沒有單人總夾時退回第一層舊規則。

    folder_rules：{"folders": {第一層夾名: 規則}, "manual_tags": {角色: tag}}，見 configs/folder_rules.json。
    """
    root = root.resolve()
    children = sorted([path for path in root.iterdir() if path.is_dir()], key=lambda p: p.name)

    records: list[FolderRecord] = []
    chibi_folders: dict[str, str] = {}
    catch_all_folders: dict[str, str] = {}
    rules = (folder_rules or {}).get("folders") or {}
    manual_tags = {str(k): str(v) for k, v in ((folder_rules or {}).get("manual_tags") or {}).items()}
    for child in children:
        if child.name in rules:
            rule_records, chibi, catch_all = records_from_folder_rule(child, root, rules[child.name])
            records.extend(rule_records)
            chibi_folders.update(chibi)
            catch_all_folders.update(catch_all)
    children = [child for child in children if child.name not in rules]
    containers = [child for child in children if is_solo_container_name(child.name)]

    if containers:
        for container in containers:
            records.append(
                FolderRecord(
                    name=container.name,
                    path=container,
                    images=list_images(container),
                    relpath=_rel(root, container),
                    kind="skip",
                    suspect_reason="單人總夾，角色在內層",
                )
            )
            leaves, nested_suspects = collect_solo_leaves(container, root)
            records.extend(leaves)
            records.extend(nested_suspects)

        leaf_names = [r.name for r in records if r.kind == "solo"]
        for record in records:
            if record.kind != "solo" or record.from_rule:
                continue
            members, unmatched = resolve_members(record.name, leaf_names)
            if members:
                record.kind = "cp"
                record.members = members
                if unmatched:
                    record.suspect_reason = "組夾名單有對不上單人夾的名字: " + "、".join(unmatched)

        characters = sorted({r.name for r in records if r.kind == "solo"})

        for child in children:
            if is_solo_container_name(child.name):
                continue
            images = list_images_deep(child)
            record = FolderRecord(
                name=child.name,
                path=child,
                images=images,
                relpath=_rel(root, child),
                kind="group",
            )
            if is_suspect_folder_name(child.name):
                record.suspect_reason = "名稱像待確認／雜項"
                record.kind = "skip"
            elif not images:
                record.suspect_reason = "沒有圖片"
                record.kind = "skip"
            else:
                members, unmatched = resolve_members(child.name, characters)
                if members:
                    record.kind = "cp"
                    record.members = members
                    if unmatched:
                        record.suspect_reason = "組夾名單有對不上單人夾的名字: " + "、".join(unmatched)
                else:
                    record.suspect_reason = "組夾拆不出已知單人"
            records.append(record)
    else:
        for child in children:
            images = list_images(child)
            reason = None
            if is_suspect_folder_name(child.name):
                reason = "名稱像待確認／雜項"
            elif not images:
                reason = "第一層沒有圖片"
            record = FolderRecord(
                name=child.name,
                path=child,
                images=images,
                relpath=_rel(root, child),
                kind="solo",
                suspect_reason=reason,
            )
            records.append(record)

        usable = [
            r for r in records if not r.from_rule and r.suspect_reason not in {"名稱像待確認／雜項", "第一層沒有圖片"}
        ]
        solo_candidates = [r.name for r in usable]
        for record in usable:
            members = parse_cp_members(record.name, [n for n in solo_candidates if n != record.name])
            if members:
                record.kind = "cp"
                record.members = members
            elif looks_like_cp_name(record.name):
                record.suspect_reason = "名稱像 CP 但拆不出已知單人"
                record.kind = "skip"
        characters = sorted({r.name for r in records if r.kind == "solo" and r.suspect_reason is None})

    cp_map: dict[str, dict[str, object]] = {}
    for record in records:
        if record.kind == "cp" and record.members:
            payload: dict[str, object] = {"members": record.members, "relpath": record.relpath}
            if record.suspect_reason and record.suspect_reason.startswith("組夾名單有對不上"):
                payload["note"] = record.suspect_reason
            cp_map[record.name] = payload

    extra: list[str] = []
    for payload in cp_map.values():
        for name in payload["members"]:
            if name not in characters:
                extra.append(str(name))
    characters = sorted(set(characters) | set(extra))
    label_to_id = {name: idx for idx, name in enumerate(characters)}

    for record in records:
        if (
            record.kind == "solo"
            and record.suspect_reason is None
            and 0 < len(record.images) < min_images_warn
        ):
            record.suspect_reason = f"圖片少於 {min_images_warn} 張（仍納入訓練）"

    suspects = [_suspect_item(record) for record in records if record.suspect_reason]

    return SeriesIndex(
        series_id=series_id,
        root=root,
        characters=characters,
        label_to_id=label_to_id,
        cp_map=cp_map,
        folders=records,
        suspects=suspects,
        chibi_folders=chibi_folders,
        catch_all_folders=catch_all_folders,
        manual_tags=manual_tags,
    )


def character_sample_rows(index: SeriesIndex) -> list[dict[str, object]]:
    """單人夾 → 該角色；CP 夾 → 每個成員都標 1。雜項／拆不開的組夾不進角色訓練。"""
    rows: list[dict[str, object]] = []
    for record in index.folders:
        if record.kind not in {"solo", "cp", "chibi"}:
            continue
        if record.suspect_reason in SKIP_TRAIN_REASONS:
            continue
        names = record.members if record.members else [record.name]
        label_ids = [index.label_to_id[name] for name in names if name in index.label_to_id]
        if not label_ids:
            continue
        for image in record.images:
            rows.append(
                {
                    "path": str(image.resolve()),
                    "relpath": image.relative_to(index.root).as_posix(),
                    "folder": record.name,
                    "folder_relpath": record.relpath,
                    "characters": names,
                    "labels": label_ids,
                }
            )
    return rows


def series_sample_rows(series_id: str, root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    root = root.resolve()
    for path in root.rglob("*"):
        if not is_image_file(path):
            continue
        rows.append(
            {
                "path": str(path.resolve()),
                "relpath": path.relative_to(root).as_posix(),
                "series": series_id,
            }
        )
    return rows


def write_series_dataset(output_dir: Path, series_roots: dict[str, Path]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    label_to_id = {name: idx for idx, name in enumerate(list(KNOWN_SERIES) + ["other"])}
    rows: list[dict[str, object]] = []
    for series_id, root in series_roots.items():
        if series_id not in label_to_id:
            raise ValueError(f"未知作品: {series_id}")
        for row in series_sample_rows(series_id, root):
            row["label"] = label_to_id[series_id]
            rows.append(row)

    save_json(
        output_dir / "label_map.json",
        {"label_to_id": label_to_id, "id_to_label": {str(v): k for k, v in label_to_id.items()}},
    )
    _write_jsonl(output_dir / "samples.jsonl", rows)
    save_json(
        output_dir / "summary.json",
        {
            "sample_count": len(rows),
            "by_series": {sid: sum(1 for r in rows if r["series"] == sid) for sid in series_roots},
        },
    )


def write_character_dataset(output_dir: Path, index: SeriesIndex) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = character_sample_rows(index)
    save_json(
        output_dir / "label_map.json",
        {
            "series": index.series_id,
            "root": str(index.root),
            "label_to_id": index.label_to_id,
            "id_to_label": {str(v): k for k, v in index.label_to_id.items()},
        },
    )
    save_json(output_dir / "cp_map.json", index.cp_map)
    solo_folders = [
        {"name": record.name, "relpath": record.relpath}
        for record in index.folders
        if record.kind == "solo" and record.suspect_reason not in SKIP_TRAIN_REASONS
    ]
    save_json(output_dir / "solo_folders.json", solo_folders)
    save_json(output_dir / "suspect_folders.json", index.suspects)
    save_json(output_dir / "chibi_folders.json", index.chibi_folders)
    save_json(output_dir / "catch_all_folders.json", index.catch_all_folders)
    save_json(output_dir / "manual_tags.json", index.manual_tags)
    _write_jsonl(output_dir / "samples.jsonl", rows)
    save_json(
        output_dir / "summary.json",
        {
            "series": index.series_id,
            "character_count": len(index.characters),
            "cp_count": len(index.cp_map),
            "sample_count": len(rows),
            "suspect_count": len(index.suspects),
            "solo_folder_count": len(solo_folders),
        },
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
