"""掃描未分作品的圖 → 作品 → 出演 → 移動到單人／已知 CP／待確認。"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from hitcat.folder_names import FOLDER_NAMES
from hitcat.constants import (
    DEFAULT_CCIP_ACCEPT,
    DEFAULT_CCIP_REFS,
    DEFAULT_CHARACTER_THRESHOLD,
    DEFAULT_FILENAME_CCIP_ACCEPT,
    DEFAULT_FILENAME_CCIP_MARGIN,
    DEFAULT_GAME_CONFIDENCE_MIN,
    DEFAULT_NO_HUMANS_THRESHOLD,
    DEFAULT_PAIR_CCIP_ACCEPT,
    DEFAULT_PAIR_CCIP_MARGIN,
    DEFAULT_PARTNER_MARGIN,
    DEFAULT_PERSON_COUNT_THRESHOLD,
    IMAGE_EXTENSIONS,
    KNOWN_SERIES,
    REVIEW_FOLDER,
    SERIES_PATH_PATTERNS,
)
NON_TOP_CP_CONTAINERS = {str(n) for n in FOLDER_NAMES.get("non_top_cp_containers", [])}

from hitcat.infer import (
    OnnxClassifier,
    is_known_series,
    load_id_to_label,
    predict_cast,
    predict_series,
)
from hitcat.io_util import emit_status, load_json, load_log, long_path, save_log, unique_destination
from hitcat.pretrained import (
    infer_series,
    load_all_tag_maps,
    merged_tag_to_solo,
    is_chibi,
    predict_tags,
    tags_to_cast,
    build_name_to_series,
    estimate_person_count,
)
from hitcat.batch_rules import (
    DEFAULT_AUTO_SPLIT_MAX_CAST,
    DEFAULT_AUTO_SPLIT_MIN_FIGURES,
    apply_aliases,
    check_variant,
    drop_ignored,
    crop_file_name,
    load_corrections,
    load_rules,
    plan_split,
    plan_unmapped_tags,
    same_person_extra,
)
from hitcat.filename_rule import (
    infer_series_from_filename,
    load_filename_index,
    match_filename,
    match_filename_detail,
    minor_figures_only,
)
from hitcat.game_infer import (
    apply_paired_cp_inference,
    match_ccip_across_games,
    verify_series_with_ccip,
)
from hitcat.router import apply_person_guard, build_cp_lookup, build_dest_relpaths, person_guard_reason, route_cast

# 主角單人圖裡找 CP 搭檔：人物框比長相、只比該主角在 cp_map 裡的搭檔，差距 ≤ 這個值才算搭檔有出現
DEFAULT_PARTNER_THRESHOLD = 0.12

def _count_significant_boxes(boxes: list[tuple[tuple[int, int, int, int], float]], min_score: float = 0.3, ratio: float = 1 / 3, iou_max: float = 0.5) -> int:
    """數畫面裡有幾個顯著且不重疊的人物框（排除背景小雜訊與同人重疊框）。"""
    kept = sorted(
        ((max(0, b[2] - b[0]) * max(0, b[3] - b[1]), b) for b, sc in boxes if sc >= min_score),
        reverse=True,
    )
    if not kept or kept[0][0] <= 0:
        return 0
    max_area = kept[0][0]
    chosen: list[tuple[int, int, int, int]] = []
    for area, box in kept:
        if area < max_area * ratio:
            continue
        overlapped = False
        for prev in chosen:
            ix1, iy1 = max(box[0], prev[0]), max(box[1], prev[1])
            ix2, iy2 = min(box[2], prev[2]), min(box[3], prev[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            pa = max(1, (prev[2] - prev[0]) * (prev[3] - prev[1]))
            union = area + pa - inter
            if union > 0 and (inter / union) >= iou_max:
                overlapped = True
                break
        if not overlapped:
            chosen.append(box)
    return len(chosen)



def guess_series_from_path(file_path: Path, root_dir: Path) -> str | None:
    try:
        parts = [part.lower() for part in file_path.relative_to(root_dir).parts]
    except ValueError:
        parts = [part.lower() for part in file_path.parts]
    joined = " ".join(parts + [file_path.stem.lower()])
    for series_id, pattern in SERIES_PATH_PATTERNS.items():
        if re.search(pattern, joined, flags=re.IGNORECASE):
            return series_id
    return None


def _md5(path: Path) -> str:
    import hashlib

    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_identical_file(folder: Path, file_path: Path) -> Path | None:
    """folder 裡已經有內容一模一樣（MD5 相同）的檔就回傳它。先比大小，大小一樣才算 MD5。"""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    size = file_path.stat().st_size
    source_hash: str | None = None
    for other in folder.iterdir():
        if not other.is_file() or other.stat().st_size != size:
            continue
        if source_hash is None:
            source_hash = _md5(file_path)
        if _md5(other) == source_hash:
            return other
    return None


def find_candidate_files(source_dir: Path, dest_dir: Path, recursive: bool = True) -> list[Path]:
    """recursive=False 只拿來源資料夾最上層的散圖，不進子資料夾。"""
    skip_top = {REVIEW_FOLDER.lower(), *[s.lower() for s in KNOWN_SERIES], "other"}
    files: list[Path] = []
    for path in (source_dir.rglob("*") if recursive else source_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name == "classification_log.json":
            continue
        try:
            rel = path.relative_to(source_dir)
        except ValueError:
            continue
        top = rel.parts[0].lower() if len(rel.parts) > 1 else ""
        # 來源底下的 待確認 一律不再撿（待確認固定留在來源資料夾）
        if top == REVIEW_FOLDER.lower():
            continue
        if source_dir.resolve() == dest_dir.resolve() and top in skip_top:
            continue
        files.append(path)
    return sorted(files)


def _load_series_bundle(models_dir: Path, series_id: str) -> tuple[OnnxClassifier, dict[int, str], dict, set[str], dict[str, str]]:
    series_dir = models_dir / "characters" / series_id
    classifier = OnnxClassifier(series_dir / "model.onnx", series_dir / "preprocess.json")
    id_to_label = load_id_to_label(series_dir / "label_map.json")
    cp_map = load_json(series_dir / "cp_map.json", {})
    if not isinstance(cp_map, dict):
        cp_map = {}
    declared = load_json(series_dir / "solo_folders.json", None)
    dest_relpaths = build_dest_relpaths(declared, cp_map)
    if isinstance(declared, list) and declared and isinstance(declared[0], dict):
        solo = {str(item["name"]) for item in declared if isinstance(item, dict) and item.get("name")}
    elif isinstance(declared, list):
        solo = {str(item) for item in declared}
    else:
        solo = set(dest_relpaths) | set(id_to_label.values())
    return classifier, id_to_label, cp_map, solo, dest_relpaths


def run_classification(
    source_dir: Path,
    dest_dir: Path,
    models_dir: Path,
    status_callback=None,
    stop_requested=None,
    game_confidence_min: float = DEFAULT_GAME_CONFIDENCE_MIN,
    character_threshold: float = DEFAULT_CHARACTER_THRESHOLD,
    use_path_rules: bool = True,
) -> tuple[int, int]:
    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)
    models_dir = Path(models_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    emit_status("開始本機分類（作品 → 出演 → 歸檔）", status_callback)

    series_model_dir = models_dir / "series"
    series_clf = OnnxClassifier(series_model_dir / "model.onnx", series_model_dir / "preprocess.json")
    series_labels = load_id_to_label(series_model_dir / "label_map.json")

    char_cache: dict[str, tuple] = {}

    log_file = dest_dir / "classification_log.json"
    log_data = load_log(log_file)
    candidates = find_candidate_files(source_dir, dest_dir)

    processed = 0
    skipped = 0

    for file_path in candidates:
        if stop_requested is not None and stop_requested():
            emit_status("已收到停止請求，結束後續處理。", status_callback)
            break

        file_key = str(file_path.resolve())
        if file_key in log_data:
            skipped += 1
            continue

        emit_status(f"辨識: {file_path.name}", status_callback)

        series_id = None
        series_confidence = None
        if use_path_rules:
            series_id = guess_series_from_path(file_path, source_dir)
            if series_id:
                emit_status(f"  路徑規則作品 = {series_id}", status_callback)

        if series_id is None:
            series_id, series_confidence = predict_series(
                series_clf, file_path, series_labels, game_confidence_min
            )
            emit_status(f"  作品模型 = {series_id} ({series_confidence:.3f})", status_callback)

        dest_folder: Path
        extra: dict[str, Any] = {"series": series_id, "series_confidence": series_confidence}

        if not is_known_series(series_id):
            # 使用者規則：待確認留在來源資料夾，不放進糧倉
            dest_folder = source_dir / REVIEW_FOLDER
            extra["route"] = "review"
            extra["reason"] = "作品是 other 或信心不足"
            emit_status(f"  → {REVIEW_FOLDER}（作品未定）", status_callback)
        else:
            if series_id not in char_cache:
                char_cache[series_id] = _load_series_bundle(models_dir, series_id)
            char_clf, id_to_label, cp_map, solo_folders, dest_relpaths = char_cache[series_id]
            cast, scores = predict_cast(char_clf, file_path, id_to_label, character_threshold)
            decision = route_cast(
                cast,
                solo_folders,
                build_cp_lookup(cp_map),
                dest_relpaths=dest_relpaths,
            )
            dest_folder = dest_dir / series_id / decision.dest_relpath
            extra.update(
                {
                    "cast": cast,
                    "route": decision.kind,
                    "reason": decision.reason,
                    "top_scores": dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:8]),
                }
            )
            emit_status(
                f"  出演 = {cast or '（空）'} → {series_id}/{decision.dest_relpath}（{decision.reason}）",
                status_callback,
            )

        destination = unique_destination(dest_folder, file_path)
        shutil.move(str(file_path), str(destination))
        log_data[file_key] = {
            "file_name": file_path.name,
            "destination": str(destination),
            **extra,
        }
        save_log(log_data, log_file)
        processed += 1

    emit_status(f"完成：處理 {processed} 張，跳過 {skipped} 張已紀錄。", status_callback)
    review_count = sum(1 for item in log_data.values() if item.get("route") == "review")
    emit_status(f"待確認（含歷史紀錄）約 {review_count} 筆。", status_callback)
    return processed, skipped


def _load_index_bundle(index_dir: Path, series_id: str) -> tuple[set[str], dict, dict[str, str], dict[str, str], dict[str, str]]:
    series_dir = index_dir / "characters" / series_id
    cp_map = load_json(series_dir / "cp_map.json", {})
    if not isinstance(cp_map, dict):
        cp_map = {}
    declared = load_json(series_dir / "solo_folders.json", [])
    dest_relpaths = build_dest_relpaths(declared, cp_map)
    if isinstance(declared, list) and declared and isinstance(declared[0], dict):
        solo = {str(item["name"]) for item in declared if isinstance(item, dict) and item.get("name")}
    elif isinstance(declared, list):
        solo = {str(item) for item in declared}
    else:
        solo = set(dest_relpaths)
    chibi = load_json(series_dir / "chibi_folders.json", {})
    catch_all = load_json(series_dir / "catch_all_folders.json", {})
    return (
        solo,
        cp_map,
        dest_relpaths,
        chibi if isinstance(chibi, dict) else {},
        catch_all if isinstance(catch_all, dict) else {},
    )


def run_pretrained_classification(
    source_dir: Path,
    series_roots: dict[str, Path],
    index_dir: Path,
    status_callback=None,
    stop_requested=None,
    character_threshold: float = DEFAULT_CHARACTER_THRESHOLD,
    use_path_rules: bool = True,
    model_name: str | None = None,
    use_ccip: bool = True,
    ccip_threshold: float = DEFAULT_CCIP_ACCEPT,
    ccip_refs: int = DEFAULT_CCIP_REFS,
    ccip_matcher=None,
    recursive: bool = True,
    dry_run: bool = False,
    log_dir: Path | None = None,
    ccip_series: list[str] | None = None,
    rules_path: Path | None = None,
    corrections_path: Path | None = None,
    auto_split: bool = True,
    person_detector=None,
    filename_rule: bool = True,
    minor_figure_rule: bool = True,
    top_cp_rule: bool = True,
    dominant_rule: bool = True,
    filename_aliases_path: Path | None = None,
    cp_requires_multi_image: bool = True,
    cross_game_verify: bool = True,
    paired_cp_inference: bool = True,
) -> tuple[int, int]:
    """用公開角色 tagger 認人，搬進各作糧倉。不需要自訓 ONNX。

    tagger 一個認得的角色都沒有時，才改用比長相（CCIP）跟單人夾比；差距 <= ccip_threshold 才當單人歸檔。
    ccip_matcher 可注入假的比對器（測試用），需有 match(path, series_ids) -> CcipGuess | None。
    """
    from hitcat.constants import DEFAULT_WD_TAGGER

    source_dir = Path(source_dir)
    index_dir = Path(index_dir)
    tagger = model_name or DEFAULT_WD_TAGGER
    emit_status("開始分類（現成角色模型，不訓練）", status_callback)
    emit_status("第一次會從 HuggingFace 下載公開模型，之後都走本機快取。", status_callback)

    tag_maps = load_all_tag_maps(index_dir, tagger)
    if not tag_maps:
        from hitcat.pretrained import tag_map_filename

        raise SystemExit(f"找不到 {tag_map_filename(tagger)}。請先跑 scripts/build_tag_map.py --model {tagger}（只抽樣建對照表，不訓練）。")
    tag_to_solo = merged_tag_to_solo(tag_maps)
    name_to_series = build_name_to_series(index_dir)
    bundle_cache: dict[str, tuple] = {}

    # 日誌寫在來源旁，避免四個糧倉各寫一份對不上；預演（dry_run）另存一份，不會擋到之後的正式分類
    log_root = Path(log_dir) if log_dir else source_dir
    log_file = log_root / ("classification_dryrun_log.json" if dry_run else "classification_log.json")
    if dry_run:
        emit_status("預演模式：只算會放到哪，不搬任何檔案。", status_callback)
    log_data = load_log(log_file)

    dest_dirs = {sid: path.resolve() for sid, path in series_roots.items() if sid in KNOWN_SERIES}
    rules = load_rules(rules_path)
    corrections = load_corrections(corrections_path)
    if ccip_series:
        emit_status(f"比長相只比：{'、'.join(ccip_series)}", status_callback)
    if corrections:
        emit_status(f"人工修正清單：{len(corrections)} 筆", status_callback)

    def _bundle(sid: str):
        if sid not in bundle_cache:
            bundle_cache[sid] = _load_index_bundle(index_dir, sid)
        return bundle_cache[sid]

    solo_relpaths_by_series: dict[str, dict[str, str]] = {}
    for sid in dest_dirs:
        if sid in rules:
            solo_relpaths_by_series[sid] = dict(_bundle(sid)[2])
    # 檔名規則：從檔名認角色（衝突時以檔名為準）
    fn_index = None
    if filename_rule:
        aliases_path = Path(filename_aliases_path) if filename_aliases_path else (
            Path(rules_path).parent / "filename_aliases.json" if rules_path else None)
        known_names = {sid: set(_bundle(sid)[0]) for sid in tag_maps if sid in dest_dirs}
        fn_index = load_filename_index(
            aliases_path,
            tag_maps={sid: m for sid, m in tag_maps.items() if sid in dest_dirs},
            catalogs={sid: r.catalog for sid, r in rules.items()},
            known_names=known_names,
        )
        emit_status(f"檔名規則：開（{len(fn_index.aliases) if fn_index else 0} 個別名）", status_callback)
    planned_folders: dict[tuple[str, str], Any] = {}
    new_folder_hits: dict[str, list[str]] = {}
    candidates = find_candidate_files(source_dir, source_dir, recursive=recursive)
    emit_status(f"找到 {len(candidates)} 張候選圖（{'含子資料夾' if recursive else '只看最上層'}）", status_callback)

    processed = 0
    skipped = 0

    for file_path in candidates:
        if stop_requested is not None and stop_requested():
            emit_status("已收到停止請求，結束後續處理。", status_callback)
            break
        file_key = str(file_path.resolve())
        if file_key in log_data:
            skipped += 1
            continue
        # 已在任一糧倉內的檔不要再搬
        if any(_is_under(file_path, dest) for dest in dest_dirs.values()):
            skipped += 1
            continue

        emit_status(f"辨識: {file_path.name}", status_callback)
        try:
            tags, general = predict_tags(file_path, threshold=character_threshold, model_name=tagger)
        except Exception as exc:
            emit_status(f"  tagger 失敗: {exc}", status_callback)
            tags, general = {}, {}
        chibi_flag = is_chibi(general)
        person_count, person_tags = estimate_person_count(general, DEFAULT_PERSON_COUNT_THRESHOLD)
        no_humans = general.get("no_humans", 0.0) >= DEFAULT_NO_HUMANS_THRESHOLD

        series_id = None
        if use_path_rules:
            series_id = guess_series_from_path(file_path, source_dir)

        scoped_map = tag_maps.get(series_id, tag_to_solo) if series_id else tag_to_solo
        if rules:
            tags = drop_ignored(tags, rules)
        cast, scores = tags_to_cast(tags, scoped_map)
        base_present = set(cast)

        # 同一人別名（例如 charBAlt → charB）：不會變成 CP
        alias_tags: list[str] = []
        alias_series: str | None = None
        for sid_r, r in rules.items():
            hits, used = apply_aliases(tags, r)
            if used:
                alias_tags += used
                alias_series = alias_series or sid_r
            for name, sc in hits.items():
                scores[name] = max(sc, scores.get(name, 0.0))
        # tagger 很有把握、但對照表沒有的角色：對到現有夾，或規劃新夾（CCIP 不能蓋過它）
        all_plans = plan_unmapped_tags(tags, scoped_map, rules, solo_relpaths_by_series) if rules else []
        folder_plans = [p for p in all_plans if p.listed]
        unlisted = [p for p in all_plans if not p.listed]
        for plan in folder_plans:
            scores[plan.name] = max(plan.score, scores.get(plan.name, 0.0))
            name_to_series.setdefault(plan.name, plan.series)
            planned_folders.setdefault((plan.series, plan.name), plan)
            if plan.series in dest_dirs:
                b_solo, _b_cp, b_rel, _b_chibi, _b_ca = _bundle(plan.series)
                b_solo.add(plan.name)
                b_rel.setdefault(plan.name, plan.relpath)
        cast = sorted(scores, key=lambda name: scores[name], reverse=True)
        if alias_series:
            for name in cast:
                name_to_series.setdefault(name, alias_series)
        if series_id is None:
            series_id = infer_series(cast, name_to_series)
        tagger_cast = list(cast)

        method = "tagger"
        ccip_log: dict[str, Any] | None = None
        general_best: float | None = None

        fn_game = infer_series_from_filename(file_path.name)
        fn_hits_raw, fn_series_list = match_filename_detail(file_path.name, fn_index) if fn_index is not None else ([], [])
        fn_series_in_dest = [s for s in fn_series_list if s in dest_dirs]
        fn_series_conflict = len(fn_series_in_dest) > 1
        fn_conflict_reason: str | None = None
        if fn_series_conflict:
            fn_hits = []
            fn_names = []
            fn_conflict_reason = "檔名同時命中多個作品（" + "、".join(fn_series_in_dest) + "），無法確定作品"
        else:
            fn_hits = [h for h in fn_hits_raw if h.series in dest_dirs]
            fn_names = list(dict.fromkeys(h.name for h in fn_hits))
        if not fn_hits and not fn_series_conflict and series_id is None and fn_game in dest_dirs:
            series_id = fn_game
        fn_decided = False
        fn_note = ""
        if fn_hits and fn_hits[0].series in dest_dirs:
            if set(fn_names) < set(cast) and (series_id is None or series_id == fn_hits[0].series):
                fn_note = "檔名吻合看圖（看圖還認出其他人，照看圖）"
            elif (len(fn_names) >= 2 and cast and set(cast) < set(fn_names)
                  and (cp_requires_multi_image or not any(h.ship for h in fn_hits))
                  and person_guard_reason(len(set(cast)), person_count, no_humans) is None):
                # 只有「這張畫面人數跟看圖認出的一樣」才照看圖；畫面人比認出的多，就照檔名（例如 #skirk #tartaglia 雙人圖）
                # 一篇貼文多張圖共用檔名：檔名列了好幾位，這張看圖只認出其中幾位 → 不算衝突，照看圖
                fn_note = "檔名列了多位，看圖認出其中的" + "、".join(cast) + "，照看圖"
                series_id = fn_hits[0].series
            else:
                if not cast:
                    fn_note = "看圖沒認出"
                elif set(fn_names) == set(cast):
                    fn_note = "檔名與看圖一致"
                else:
                    fn_note = "檔名與看圖衝突，以檔名為準（看圖：" + "、".join(cast) + "）"
                cast = fn_names
                method = "filename"
                series_id = fn_hits[0].series
                fn_decided = True

        def _matcher():
            nonlocal ccip_matcher
            if ccip_matcher is None:
                from hitcat.ccip_match import CcipFallback

                ccip_matcher = CcipFallback(index_dir, refs=ccip_refs, status_callback=status_callback)
            return ccip_matcher

        def _allowed(candidates: list[str]) -> list[str]:
            return [s for s in candidates if ccip_series is None or s in ccip_series]

        cross_game_log: dict[str, Any] | None = None
        cross_game_blocked: str | None = None
        if fn_series_conflict:
            # 檔名跨作品衝突：不盲猜第一個作品；送待確認（若單人且 CCIP 嚴格過門檻可作為唯一依據）
            series_id = None
            cast = []
            cross_game_blocked = fn_conflict_reason
        elif (
            cross_game_verify
            and use_ccip
            and not fn_decided
            and not fn_hits
            and fn_game is None
            and cast
            and series_id in dest_dirs
        ):
            verify_targets = _allowed(list(dest_dirs))
            if len(verify_targets) >= 2:
                try:
                    verified_sid, cg_detail = verify_series_with_ccip(
                        file_path, series_id, cast, scores, _matcher(), verify_targets, ccip_threshold=ccip_threshold
                    )
                    if cg_detail:
                        cross_game_log = cg_detail
                    if verified_sid is None:
                        series_id = None
                        cast = []
                        cross_game_blocked = cg_detail.get("reason") or "跨作品驗證未通過，作品不確定"
                        emit_status(f"  跨作品驗證擋下：{cross_game_blocked}", status_callback)
                except Exception as exc:
                    emit_status(f"  跨作品驗證失敗: {exc}", status_callback)

        if not cast and use_ccip and not unlisted and not cross_game_blocked:
            ccip_targets = _allowed([series_id] if series_id in dest_dirs else list(dest_dirs))
            if ccip_targets:
                ambiguous_game_reason: str | None = None
                try:
                    if len(ccip_targets) >= 2 and cross_game_verify:
                        guess, ambiguous_game_reason, _pg = match_ccip_across_games(
                            file_path, _matcher(), ccip_targets, ccip_threshold=ccip_threshold
                        )
                    else:
                        guess = _matcher().match(file_path, ccip_targets)
                except Exception as exc:
                    guess = None
                    emit_status(f"  比長相失敗: {exc}", status_callback)
                if guess is not None:
                    general_best = guess.score
                    accepted = guess.score <= ccip_threshold and ambiguous_game_reason is None
                    ccip_log = {
                        "guess": guess.name,
                        "series": guess.series,
                        "difference": round(guess.score, 4),
                        "threshold": ccip_threshold,
                        "accepted": accepted,
                        "nearest_ref": guess.nearest_ref,
                    }
                    if ambiguous_game_reason:
                        ccip_log["blocked"] = ambiguous_game_reason
                    emit_status(
                        f"  比長相 = {guess.name}（{guess.series}，差距 {guess.score:.3f}）"
                        f"{'→ 接受' if accepted else '→ 未過門檻，留待確認'}",
                        status_callback,
                    )
                    blocked = person_guard_reason(1, person_count, no_humans) if accepted else None
                    if blocked:
                        # 比長相一次只認一個人，多人圖不採用
                        ccip_log["accepted"] = False
                        ccip_log["blocked"] = blocked
                        emit_status(f"  比長相不採用：{blocked}", status_callback)
                    elif accepted:
                        method = "ccip"
                        cast = [guess.name]
                        series_id = guess.series

        # variantA（變體夾）：tagger 說 base 或什麼都沒認出；在人數檢查之前
        variant = None
        variant_series = None
        for sid_r, r in ([] if fn_decided else rules.items()):
            if not r.variants or sid_r not in dest_dirs or (series_id not in (None, sid_r) and tagger_cast):
                continue
            feat_cache: dict[str, Any] = {}

            def _qf():
                if "q" not in feat_cache:
                    feat_cache["q"] = _matcher().features(file_path)
                return feat_cache["q"]

            variant = check_variant(
                file_path.name,
                tagger_cast,
                r,
                dest_dirs[sid_r],
                _qf if use_ccip else None,
                _matcher() if use_ccip else None,
                general_best=general_best,
                accept=ccip_threshold,
            )
            if variant is not None:
                variant_series = sid_r
                break

        extra: dict[str, Any] = {
            "series": series_id,
            "raw_tags": dict(sorted(tags.items(), key=lambda kv: kv[1], reverse=True)[:8]),
            "cast": cast,
            "chibi": chibi_flag,
            "backend": "pretrained-wd14",
            "method": method,
            "person_count": person_count,
            "person_tags": person_tags,
            "no_humans": no_humans,
        }
        if fn_hits:
            extra["filename_hits"] = [{"name": h.name, "matched": h.matched, **({"ship": True} if h.ship else {})} for h in fn_hits]
            extra["filename_note"] = fn_note
            extra["filename_decided"] = fn_decided
            if fn_decided:
                extra["image_cast"] = tagger_cast
        if fn_series_conflict:
            extra["filename_series_conflict"] = fn_series_in_dest
        if cross_game_log is not None:
            extra["cross_game_verify"] = cross_game_log
        if ccip_log is not None:
            extra["ccip"] = ccip_log
        if alias_tags:
            extra["alias_tags"] = alias_tags
        if folder_plans:
            extra["folder_plans"] = [
                {"tag": p.tag, "name": p.name, "relpath": p.relpath, "exists": p.exists, "score": round(p.score, 3)}
                for p in folder_plans
            ]

        if unlisted:
            extra["unlisted_tags"] = {p.tag: round(p.score, 3) for p in unlisted}
        decision = None
        guard_text = None
        pre_guard_kind = None
        if fn_decided:
            from hitcat.router import RouteDecision

            solo, cp_map, dest_relpaths, chibi_folders, _ca = _bundle(series_id)
            hit_text = "、".join(f"「{h.matched}」→{h.name}" for h in fn_hits)
            if len(cast) == 1:
                name = cast[0]
                rel = None
                kind = "solo"
                if chibi_flag and name in chibi_folders:
                    rel, kind = chibi_folders[name], "chibi"
                elif name in solo:
                    rel = dest_relpaths.get(name, name)
                elif fn_index.relpath(series_id, name) and (dest_dirs[series_id] / fn_index.relpath(series_id, name)).is_dir():
                    rel = fn_index.relpath(series_id, name)
                if rel:
                    decision = RouteDecision(kind, name, f"由檔名判斷：{hit_text}（{fn_note}）", rel)
                else:
                    decision = RouteDecision("review", REVIEW_FOLDER, f"由檔名判斷：{hit_text}，但糧倉沒有這個資料夾", REVIEW_FOLDER)
            else:
                # 判斷看圖是否真的多人（新規則：只有看圖 ≥2 人才進 CP 夾）
                fn_ship = any(h.ship for h in fn_hits)
                img_multi = (person_count is not None and person_count >= 2) or len(set(tagger_cast)) >= 2
                if not img_multi and cp_requires_multi_image and person_count is None:
                    try:
                        from PIL import Image as _PILImage
                        from hitcat.batch_rules import detect_people

                        _m_img = _PILImage.open(long_path(file_path)).convert("RGB")
                        _m_boxes = (person_detector or detect_people)(_m_img)
                        if _count_significant_boxes(_m_boxes) >= 2:
                            img_multi = True
                    except Exception:
                        pass
                extra["image_multi"] = img_multi

                # 看圖為單人時：在檔名候選名單內認出是誰（即使有 CP 合稱也照新規則先認單人）
                run_fn_ccip = (
                    (not img_multi and cp_requires_multi_image and use_ccip)
                    or (not cp_requires_multi_image and not fn_ship and not tagger_cast and use_ccip
                        and person_guard_reason(1, person_count, no_humans) is None)
                )
                if not img_multi and cp_requires_multi_image and len(tagger_cast) == 1 and tagger_cast[0] in solo:
                    tc = tagger_cast[0]
                    decision = RouteDecision("solo", tc, f"由檔名判斷：{hit_text}；看圖單人且 tagger 認出是{tc}", dest_relpaths.get(tc, tc))
                    cast = [tc]
                    extra["cast"] = cast
                elif run_fn_ccip:
                    try:
                        g = _matcher().match_feature(_matcher().features(long_path(file_path)), [series_id], list(cast))
                    except Exception as exc:
                        g = None
                        emit_status(f"  檔名多人比長相失敗: {exc}", status_callback)
                    if g is not None:
                        margin = (float(g.ranking[1][1]) - float(g.ranking[0][1])) if len(g.ranking) >= 2 else None
                        strict_ok = g.score <= ccip_threshold and g.name in solo
                        margin_ok = (
                            cp_requires_multi_image
                            and g.name in solo
                            and g.score <= DEFAULT_FILENAME_CCIP_ACCEPT
                            and margin is not None
                            and margin >= DEFAULT_FILENAME_CCIP_MARGIN
                        )
                        accepted_fn_ccip = strict_ok or margin_ok
                        extra["filename_ccip"] = {
                            "guess": g.name,
                            "difference": round(g.score, 4),
                            "margin": round(margin, 4) if margin is not None else None,
                            "threshold": ccip_threshold,
                            "accepted": accepted_fn_ccip,
                        }
                        if (
                            g.name in solo
                            and g.score <= DEFAULT_PAIR_CCIP_ACCEPT
                            and margin is not None
                            and margin >= DEFAULT_PAIR_CCIP_MARGIN
                        ):
                            extra["pair_candidate_char"] = g.name
                        if accepted_fn_ccip:
                            decision = RouteDecision(
                                "solo",
                                g.name,
                                f"由檔名判斷：{hit_text}；看圖單人，比長相在這幾位裡認出是{g.name}（差距 {g.score:.3f}）",
                                dest_relpaths.get(g.name, g.name),
                            )
                            cast = [g.name]
                            extra["cast"] = cast
                key = frozenset(cast)
                folder = build_cp_lookup(cp_map).get(key) if decision is None else None
                rel = dest_relpaths.get(folder, folder) if folder else None
                if folder is None and decision is None:
                    folder = fn_index.cp_sets.get(series_id, {}).get(key)
                    rel = folder
                if decision is not None:
                    pass
                elif cp_requires_multi_image and not img_multi:
                    decision = RouteDecision("review", REVIEW_FOLDER, f"由檔名判斷：{hit_text}；看圖只有 1 人且認不出是哪一位，留待確認", REVIEW_FOLDER)
                elif folder:
                    decision = RouteDecision("cp", folder, f"由檔名判斷：{hit_text}；多人有 CP 夾", rel)
                else:
                    decision = RouteDecision("review", REVIEW_FOLDER, f"由檔名判斷：{hit_text}；多人但沒有對應 CP 夾", REVIEW_FOLDER)
            dest_folder = source_dir / REVIEW_FOLDER if decision.kind == "review" else dest_dirs[series_id] / decision.dest_relpath
            extra.update({"route": decision.kind, "reason": decision.reason, "series": series_id})
            emit_status(f"  檔名 = {cast} → {decision.dest_relpath}（{decision.reason}）", status_callback)
        elif unlisted and variant is None:
            # tagger 很有把握認出名冊沒有的角色：不建夾、不讓比長相硬猜，送待確認
            dest_folder = source_dir / REVIEW_FOLDER
            extra.update({"route": "review", "reason": "tagger 認出名冊沒有的角色：" + "、".join(p.tag for p in unlisted) + "（請補進 routing_rules.json 名冊）"})
            emit_status(f"  → {REVIEW_FOLDER}（{extra['reason']}）", status_callback)
        elif variant is not None:
            series_id = variant_series
            extra["series"] = series_id
            extra["method"] = "variant"
            extra["variant"] = {"name": variant.name, "via": variant.via, **variant.detail}
            from hitcat.router import RouteDecision

            via = "檔名" if variant.via == "filename" else "比長相"
            decision = RouteDecision("variant", variant.name, f"{variant.name}規則（{via}）", variant.relpath)
            dest_folder = dest_dirs[series_id] / variant.relpath
            extra.update({"route": "variant", "reason": decision.reason})
            emit_status(f"  → {series_id}/{variant.relpath}（{decision.reason}）", status_callback)
        elif series_id not in dest_dirs:
            dest_folder = source_dir / REVIEW_FOLDER
            extra["route"] = "review"
            extra["reason"] = cross_game_blocked or (ccip_log or {}).get("blocked") or "認不出作品，或出演對不到任何單人夾"
            emit_status(f"  → {REVIEW_FOLDER}（作品未定；tag={list(tags)[:5]}）", status_callback)
        else:
            solo, cp_map, dest_relpaths, chibi_folders, catch_all_folders = _bundle(series_id)
            decision = route_cast(
                cast,
                solo,
                build_cp_lookup(cp_map),
                dest_relpaths=dest_relpaths,
                chibi_folders=chibi_folders,
                is_chibi=chibi_flag,
                catch_all_folders=catch_all_folders,
            )
            extra_people = same_person_extra(file_path.name, cast, alias_tags, base_present, rules.get(series_id))
            if extra_people:
                extra["same_person_extra"] = extra_people
            guard_text = person_guard_reason(len(set(cast)) + extra_people, person_count, no_humans)
            pre_guard_kind = decision.kind
            decision = apply_person_guard(
                decision,
                cast,
                guard_text,
                catch_all_folders=catch_all_folders,
            )
            if decision.kind == "review" and (ccip_log or {}).get("blocked"):
                decision = type(decision)("review", decision.folder_name, ccip_log["blocked"], decision.dest_relpath)
            dest_root = dest_dirs[series_id]
            if decision.kind != "review" and REVIEW_FOLDER in Path(decision.dest_relpath).parts:
                # 保險：任何指到糧倉裡「待確認」的路徑都改回來源的待確認
                decision = type(decision)("review", REVIEW_FOLDER, decision.reason, REVIEW_FOLDER)
            # 使用者規則：待確認一律留在來源資料夾（例如來源資料夾底下的 待確認），不在糧倉裡建待確認
            if decision.kind == "review":
                dest_folder = source_dir / REVIEW_FOLDER
                shown = f"來源/{REVIEW_FOLDER}"
            else:
                dest_folder = dest_root / decision.dest_relpath
                shown = f"{series_id}/{decision.dest_relpath}"
            extra.update({"route": decision.kind, "reason": decision.reason})
            emit_status(
                f"  出演 = {cast or '（空）'}［{method}］ → {shown}（{decision.reason}）",
                status_callback,
            )

        # 配角規則：多人圖裡其他人物框都小於主角（最大的人物框）的 1/3 → 歸主角單人夾
        # t166u：擴大到所有角色——最大的人物框是誰（比長相）就歸誰；配角框都 < 主角 1/3
        if (minor_figure_rule and extra.get("route") == "review" and not unlisted and variant is None
                and (not fn_decided or dominant_rule)):
            uc = list(dict.fromkeys(cast))
            mf_main = None
            mf_candidates = None
            mf_series = series_id
            mf_any = False  # 主角框比長相時不限名單（所有角色）
            if fn_decided:
                # 檔名列多位但沒有 CP 夾：最大的人物框在檔名這幾位裡比長相
                if len(uc) >= 2 and use_ccip:
                    mf_candidates = uc
            elif len(uc) == 1 and pre_guard_kind in ("solo", "chibi") and guard_text and guard_text.startswith("畫面人數比"):
                mf_main = uc[0]
            elif len(uc) >= 2 and pre_guard_kind == "review" and use_ccip:
                mf_candidates = uc
            elif not uc and ccip_log and ccip_log.get("blocked", "").startswith("畫面人數比") and ccip_log.get("difference", 9) <= ccip_threshold:
                mf_main = ccip_log.get("guess")
                mf_series = ccip_log.get("series")
            elif not uc and dominant_rule and use_ccip and series_id is None and person_count != 1 and ccip_log:
                # 整張比長相沒過門檻／被人數擋：改用最大的人物框去比所有角色
                mf_any = True
                mf_series = ccip_log.get("series") or (ccip_series[0] if ccip_series else None)
            if (mf_main or mf_candidates or mf_any) and mf_series in dest_dirs:
                from PIL import Image as _PILImage
                from hitcat.batch_rules import detect_people
                from hitcat.router import RouteDecision

                try:
                    mf_img = _PILImage.open(long_path(file_path)).convert("RGB")
                    mf_boxes = (person_detector or detect_people)(mf_img)
                except Exception as exc:
                    mf_img, mf_boxes = None, []
                    emit_status(f"  人物框偵測失敗: {exc}", status_callback)
                mf_ok, mf_detail = minor_figures_only(mf_boxes)
                if mf_ok and mf_any:
                    try:
                        g = _matcher().match_feature(_matcher().features(mf_img.crop(tuple(mf_detail["main_box"]))), [mf_series])
                    except Exception as exc:
                        g = None
                        emit_status(f"  主角比長相失敗: {exc}", status_callback)
                    if g is not None and g.score <= ccip_threshold:
                        mf_main = g.name
                        mf_detail.update({"main_difference": round(g.score, 4), "dominant": "all"})
                    else:
                        mf_ok = False
                        mf_detail["why"] = "認不出最大的人物是誰"
                elif mf_ok and mf_main and dominant_rule and use_ccip and not uc:
                    pass
                elif mf_ok and mf_main and dominant_rule and use_ccip:
                    # 看圖只認出一位：確認最大的人物框真的是他；框明顯是另一位（≤門檻、而他 > 0.15）就改歸那位
                    try:
                        q = _matcher().features(mf_img.crop(tuple(mf_detail["main_box"])))
                        g = _matcher().match_feature(q, [mf_series])
                        if g is not None and g.name != mf_main and g.score <= ccip_threshold:
                            g_self = _matcher().match_feature(q, [mf_series], [mf_main])
                            mf_detail["main_check"] = {"best": g.name, "best_difference": round(g.score, 4),
                                                       "cast_difference": round(g_self.score, 4) if g_self else None}
                            if g_self is None or g_self.score > 0.25:  # 0.15 會把已確認的 P230（charY 0.19）誤改
                                mf_detail["dominant"] = f"最大的人物框比長相是{g.name}，不是{mf_main}"
                                mf_main = g.name
                    except Exception as exc:
                        emit_status(f"  主角框確認失敗: {exc}", status_callback)
                if mf_ok and mf_candidates:
                    try:
                        g = _matcher().match_feature(_matcher().features(mf_img.crop(tuple(mf_detail["main_box"]))), [mf_series], mf_candidates)
                    except Exception as exc:
                        g = None
                        emit_status(f"  主角比長相失敗: {exc}", status_callback)
                    if g is not None and g.score <= ccip_threshold:
                        mf_main = g.name
                        mf_detail["main_difference"] = round(g.score, 4)
                    else:
                        mf_ok = False
                        mf_detail["why"] = "認不出最大的人物是誰"
                mf_detail.update({"main": mf_main, "applied": False})
                extra["minor_figure"] = mf_detail
                if mf_ok and mf_main:
                    m_solo, _m_cp, m_rel, m_chibi, m_ca = _bundle(mf_series)
                    d2 = route_cast([mf_main], m_solo, {}, dest_relpaths=m_rel, chibi_folders=m_chibi,
                                    is_chibi=chibi_flag, catch_all_folders=m_ca)
                    if d2.kind in ("solo", "chibi", "catch_all"):
                        mf_detail["applied"] = True
                        series_id = mf_series
                        decision = RouteDecision(d2.kind, d2.folder_name, f"配角人物框都小於主角的 1/3：歸主角{mf_main}", d2.dest_relpath)
                        dest_folder = dest_dirs[mf_series] / d2.dest_relpath
                        extra.update({"route": d2.kind, "reason": decision.reason, "series": mf_series})
                        if not uc or mf_detail.get("dominant"):
                            cast = [mf_main]
                            extra["cast"] = cast
                            extra["method"] = "ccip"
                        if mf_detail.get("dominant") or fn_decided:
                            decision = RouteDecision(d2.kind, d2.folder_name, f"佔比最大的角色規則：最大的人物框是{mf_main}，其他人物框都 < 1/3", d2.dest_relpath)
                            extra["reason"] = decision.reason
                        emit_status(f"  配角規則 → {mf_series}/{d2.dest_relpath}", status_callback)

        # 使用者規則（t162u）：granaryGenshin第一層的 CP 夾最高級——成員都有出現（看圖、檔名、或配角比長相認出搭檔）
        # 就進那個 CP 夾，不看配角面積、不看人數；第一層沒有符合的，才用 solo／other_cp 的雙人規則，再來才是單人
        if (top_cp_rule and series_id in dest_dirs and variant is None and not unlisted
                and not (cp_requires_multi_image and extra.get("image_multi") is False)
                and extra.get("route") in ("solo", "chibi", "review", "cp", "catch_all")):
            # catch_all（例如 catchAllA）本身就是第一層夾：只往它自己底下更細的 CP 子夾（例如 cpPairF）送，不改到別的夾
            from hitcat.router import RouteDecision, _cp_members_and_relpath

            t_solo, t_cp, t_rel, t_chibi, _t_ca = _bundle(series_id)
            solo_tops = {Path(r).parts[0] for r in [t_rel.get(n) for n in t_solo] + list(t_chibi.values()) if r and Path(r).parts}
            entries = []
            for t_name, t_raw in (t_cp or {}).items():
                t_mem, t_relp = _cp_members_and_relpath(t_raw, t_name)
                t_mem = frozenset(t_mem)
                if len(t_mem) >= 2 and t_relp:
                    t_parts = Path(t_relp).parts
                    entries.append((t_name, t_mem, t_relp, bool(t_parts) and t_parts[0] not in solo_tops and t_parts[0] not in NON_TOP_CP_CONTAINERS))
            route_now = extra.get("route")
            uc_now = list(dict.fromkeys(cast))
            # 已核可的例外：檔名列多位、這張畫面只有看圖認出的那位 → 檔名的其他名字不算「有出現」
            fn_seen = [] if fn_note.startswith("檔名列了多位") else list(fn_names)
            # 檔名為準時（衝突），看圖認出的人不算「有出現」；搭檔只能靠畫面人物框比長相找
            evidence = (set() if fn_decided else set(tagger_cast) | set(fn_seen)) | set(uc_now)
            partner_found: dict[str, float] = {}
            if route_now in ("solo", "chibi") and len(uc_now) == 1 and use_ccip and (person_count is None or person_count >= 2):
                p_main = uc_now[0]
                p_cands = sorted({n for _n, m, _r, _t in entries if p_main in m and len(m) == 2 for n in m if n != p_main})
                if p_cands:
                    try:
                        from PIL import Image as _PILImage
                        from hitcat.batch_rules import detect_people

                        p_img = _PILImage.open(long_path(file_path)).convert("RGB")
                        p_boxes = [b for b in (person_detector or detect_people)(p_img) if b[1] >= 0.3]
                        p_best: dict[str, float] = {}
                        p_pool = [p_main] + [c for c in p_cands if c != p_main]
                        for p_box, _p_score in p_boxes[:8]:
                            g = _matcher().match_feature(_matcher().features(p_img.crop(tuple(p_box))), [series_id], p_pool)
                            if g is None or g.name == p_main:
                                continue
                            rk_map = dict(g.ranking)
                            main_sc = rk_map.get(p_main)
                            if main_sc is not None and (float(main_sc) - float(g.score)) < DEFAULT_PARTNER_MARGIN:
                                continue
                            if g.score < p_best.get(g.name, 9.0):
                                p_best[g.name] = float(g.score)
                        partner_found = {n: s for n, s in p_best.items() if s <= DEFAULT_PARTNER_THRESHOLD}
                        extra["partner_search"] = {"main": p_main, "candidates": p_cands, "boxes": len(p_boxes),
                                                   "best": {n: round(s, 4) for n, s in p_best.items()},
                                                   "threshold": DEFAULT_PARTNER_THRESHOLD, "found": sorted(partner_found)}
                    except Exception as exc:
                        emit_status(f"  找搭檔失敗: {exc}", status_callback)
            evidence |= set(partner_found)

            def _pick(cands_):
                if not cands_:
                    return None
                mx = max(len(c[1]) for c in cands_)
                best_ = [c for c in cands_ if len(c[1]) == mx]
                rels_ = {c[2] for c in best_}
                if len(rels_) == 1:
                    return best_[0][0], best_[0][2], ""
                firsts = {Path(r).parts[0] for r in rels_}
                if len(firsts) == 1 and (dest_dirs[series_id] / next(iter(firsts))).is_dir():
                    f0 = next(iter(firsts))
                    return f0, f0, "（同一個第一層夾裡有好幾個子夾都符合，放第一層夾）"
                return None, "、".join(sorted(c[0] for c in best_)), ""

            cur_rel = decision.dest_relpath if (decision is not None and route_now == "cp") else None
            already_top = cur_rel is not None and any(c[2] == cur_rel and c[3] for c in entries)
            chosen = None
            if not already_top and len(evidence) >= 2:
                ca_rel = (decision.dest_relpath.rstrip("/") + "/") if (route_now == "catch_all" and decision is not None) else None
                # t180u：已經完全符合某個子夾（例如 cpTrioA＝charF＋charG＋charH）時，第一層只用成員一樣多或更多的夾蓋過去
                cur_n = max((len(c[1]) for c in entries if cur_rel is not None and c[2] == cur_rel and c[1] <= evidence), default=0)
                pk = _pick([c for c in entries if c[3] and c[1] <= evidence and len(c[1]) >= cur_n and (ca_rel is None or c[2].startswith(ca_rel))])
                if ca_rel is not None and pk and pk[0] and not pk[1].startswith(ca_rel):
                    pk = None
                if pk and pk[0]:
                    chosen = (pk[0], pk[1], "第一層 CP 夾最高級：" + "、".join(sorted(evidence)) + pk[2])
                elif pk:
                    extra["top_cp_ambiguous"] = pk[1]
                elif partner_found and route_now in ("solo", "chibi"):
                    duo = {uc_now[0]} | set(partner_found)
                    pk = _pick([c for c in entries if not c[3] and uc_now[0] in c[1] and c[1] <= duo])
                    if pk and pk[0]:
                        chosen = (pk[0], pk[1], f"比長相在畫面裡找到{uc_now[0]}的搭檔" + "、".join(sorted(partner_found)) + "，照雙人規則" + pk[2])
            # t183u：選到的是子夾，但畫面裡同一個上層團體夾的成員比子夾多（例：charAk＋charAl＋charJ → groupTrain，不放cp_pair_j）→ 放上層團體夾
            base_rel = chosen[1] if chosen else cur_rel
            if base_rel and len(evidence) >= 3:
                base_m = next((c[1] for c in entries if c[2] == base_rel), None)
                if base_m is not None:
                    ups = [c for c in entries if c[2] != base_rel and base_rel.startswith(c[2].rstrip("/") + "/")
                           and base_m <= c[1] and len(c[1] & evidence) > len(base_m)]
                    if ups:
                        g_ = max(ups, key=lambda c: (len(c[1] & evidence), -len(c[2])))
                        chosen = (g_[0], g_[2], "團體夾成員比子夾多：" + "、".join(sorted(evidence & g_[1]))
                                  + f" 都是 {g_[0]} 的成員，放團體夾（不放子夾 {Path(base_rel).name}）")
            if chosen and (dest_dirs[series_id] / chosen[1]).is_dir():
                t_fold, t_relp, t_why = chosen
                if partner_found:
                    t_why += "（搭檔比長相：" + "、".join(f"{n} {s:.3f}" for n, s in sorted(partner_found.items())) + "）"
                extra["top_cp"] = {"from_route": route_now, "evidence": sorted(evidence), "folder": t_fold}
                decision = RouteDecision("cp", t_fold, t_why, t_relp)
                dest_folder = dest_dirs[series_id] / t_relp
                extra.update({"route": "cp", "reason": t_why, "series": series_id})
                emit_status(f"  → {series_id}/{t_relp}（{t_why}）", status_callback)

        # 多人 Q 版群像（預設 ≥3 人）→ 設定的群像 Q 版資料夾（不影響單人／雙人 Q 版）
        group_chibi = FOLDER_NAMES.get("group_chibi")
        if isinstance(group_chibi, dict) and group_chibi.get("relpath"):
            gc_series = str(group_chibi.get("series", "HSR"))
            gc_rel = str(group_chibi["relpath"]).replace("\\", "/").strip("/")
            gc_folder = dest_dirs[gc_series] / gc_rel if gc_series in dest_dirs else None
            if (
                series_id == gc_series
                and chibi_flag
                and (person_count or 0) >= int(group_chibi.get("min_people", 3))
                and gc_folder is not None
                and gc_folder.is_dir()
            ):
                from hitcat.router import RouteDecision

                gc_name = Path(gc_rel).name
                decision = RouteDecision("chibi", gc_name, f"多人 Q 版群像 → {gc_name}", gc_rel)
                dest_folder = gc_folder
                extra.update({"route": "chibi", "reason": decision.reason, "series": gc_series})
                emit_status(f"  → {gc_series}/{gc_rel}（多人 Q 版群像）", status_callback)

        # 人工修正清單：最後蓋過
        correction = corrections.get(file_path.name)
        split_names: list[str] | None = None
        split_reason = ""
        if correction is not None:
            extra["auto_plan"] = {"route": extra.get("route"), "folder": str(dest_folder)}
            if correction.status == "split":
                split_names = correction.split or None
                split_reason = "人工修正清單：分割"
            elif correction.dest:
                dest_folder = Path(correction.dest)
                extra.update({"route": "manual", "reason": "人工修正清單", "method": "manual"})
                emit_status(f"  人工修正 → {dest_folder}", status_callback)
        elif (
            auto_split
            and use_ccip
            and extra.get("route") == "review"
            and 2 <= len(set(cast)) <= DEFAULT_AUTO_SPLIT_MAX_CAST
            and series_id in dest_dirs
            and all(name in _bundle(series_id)[0] for name in cast)
        ):
            split_names = list(dict.fromkeys(cast))
            split_reason = "多人圖沒有對應 CP：自動分割"

        if split_names is not None or (correction is not None and correction.status == "split"):
            sid_split = series_id if series_id in dest_dirs else None
            if sid_split is None and split_names:
                sid_split = next((name_to_series[n] for n in split_names if n in name_to_series), None)
            sid_split = sid_split or (ccip_series[0] if ccip_series else "原神")
            try:
                img, crops = plan_split(file_path, _matcher(), [sid_split], split_names, detector=person_detector)
            except Exception as exc:
                img, crops = None, []
                emit_status(f"  分割失敗: {exc}", status_callback)
            accepted_crops = [c for c in crops if c.accepted]
            figures = sum(1 for c in crops)
            matched = {c.character for c in accepted_crops}
            is_manual = correction is not None
            ok = bool(accepted_crops) and (
                is_manual or (figures >= DEFAULT_AUTO_SPLIT_MIN_FIGURES and matched >= set(split_names or []))
            )
            crop_log = []
            if ok and img is not None:
                _solo, _cp, relpaths_s, _c, _ca = _bundle(sid_split)
                for c in crops:
                    item = {"index": c.index, "box": list(c.box), "person_score": round(c.person_score, 2),
                            "character": c.character, "difference": c.difference, "accepted": c.accepted}
                    if c.accepted:
                        folder = dest_dirs[sid_split] / relpaths_s.get(c.character, c.character)
                        target = folder / crop_file_name(file_path, c)
                        item["dest"] = str(target)
                        piece = img.crop(c.box)
                        if dry_run:
                            prev = log_root / "分割預覽" / f"{file_path.stem}__split{c.index}_{c.character}.png"
                            prev.parent.mkdir(parents=True, exist_ok=True)
                            thumb = piece.copy()
                            thumb.thumbnail((480, 480))
                            thumb.save(prev)
                            item["preview"] = str(prev)
                            item["folder_exists"] = folder.exists()
                        else:
                            folder.mkdir(parents=True, exist_ok=True)
                            target = unique_destination(folder, target)
                            piece.save(long_path(target))
                            item["dest"] = str(target)
                    crop_log.append(item)
                extra.update({
                    "route": "split", "method": "split", "reason": split_reason,
                    "split": crop_log, "split_series": sid_split, "source_path": str(file_path),
                })
                if dry_run:
                    extra["dry_run"] = True
                emit_status(f"  分割：{len(accepted_crops)} 塊 → {sorted(matched)}（原圖留在原地）", status_callback)
                log_data[file_key] = {"file_name": file_path.name, "destination": str(file_path), **extra}
                save_log(log_data, log_file)
                processed += 1
                continue
            extra["split_attempt"] = {
                "figures": figures,
                "matched": sorted(x for x in matched if x),
                "best": [[c.character, c.difference] for c in crops][:12],
            }
            if is_manual:
                dest_folder = source_dir / REVIEW_FOLDER
                extra.update({"route": "review", "reason": "人工要分割，但切不出符合的角色"})

        if extra.get("route") not in ("review",) and not Path(dest_folder).exists():
            extra["new_folder"] = str(dest_folder)
            new_folder_hits.setdefault(str(dest_folder), []).append(file_path.name)

        duplicate = find_identical_file(dest_folder, file_path)
        if duplicate is not None:
            # 目的夾已有一模一樣的檔：不搬，原圖留在原地
            destination = duplicate
            extra.update({"duplicate_of": str(duplicate), "source_path": str(file_path), "skipped": "duplicate"})
            if dry_run:
                extra["dry_run"] = True
            emit_status(f"  重複，已跳過（{dest_folder.name} 已有相同檔案 {duplicate.name}）", status_callback)
        elif dry_run:
            destination = dest_folder / file_path.name
            extra.update({"dry_run": True, "source_path": str(file_path), "already_exists": destination.exists()})
        else:
            destination = unique_destination(dest_folder, file_path)
            shutil.move(long_path(file_path), long_path(destination))
        log_data[file_key] = {
            "file_name": file_path.name,
            "destination": str(destination),
            **extra,
        }
        save_log(log_data, log_file)
        processed += 1

    if paired_cp_inference and log_data:
        _cp_lookups = {sid: build_cp_lookup(_bundle(sid)[1]) for sid in dest_dirs}
        _relpaths_by_sid = {sid: _bundle(sid)[2] for sid in dest_dirs}
        paired_n = apply_paired_cp_inference(
            log_data,
            _cp_lookups,
            _relpaths_by_sid,
            dest_dirs,
            dry_run=dry_run,
            emit_status=lambda msg: emit_status(msg, status_callback),
        )
        if paired_n:
            save_log(log_data, log_file)
    emit_status(f"完成：處理 {processed} 張，跳過 {skipped} 張已紀錄。", status_callback)
    if new_folder_hits:
        verb = "會新建" if dry_run else "已新建"
        for folder, names in sorted(new_folder_hits.items()):
            emit_status(f"  {verb}資料夾：{folder}（{len(names)} 張）", status_callback)
        if not dry_run:
            _persist_new_folders(index_dir, dest_dirs, planned_folders, new_folder_hits, tagger)
    if log_file.exists():
        from hitcat.report import write_report

        try:
            report_path, _stats = write_report(
                log_file,
                log_file.parent / ("分類預覽.html" if dry_run else "分類報告.html"),
                title="Hitcat 分類預覽（沒有搬檔）" if dry_run else "Hitcat 分類報告",
            )
            emit_status(f"分類報告：{report_path}", status_callback)
        except Exception as exc:  # 報告失敗不影響分類結果
            emit_status(f"分類報告產生失敗: {exc}", status_callback)
    return processed, skipped


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root)
        return True
    except ValueError:
        return False


def _persist_new_folders(index_dir: Path, dest_dirs: dict[str, Path], planned: dict, hits: dict[str, list[str]], model_name: str | None = None) -> None:
    """正式分類真的建了新角色夾：寫回索引（solo_folders.json、tag_map.json），下次直接認得。"""
    from hitcat.io_util import save_json

    created = {str(Path(f).resolve()) for f in hits}
    for (sid, name), plan in planned.items():
        if sid not in dest_dirs or plan.exists:
            continue
        if str((dest_dirs[sid] / plan.relpath).resolve()) not in created:
            continue
        series_dir = Path(index_dir) / "characters" / sid
        solos = load_json(series_dir / "solo_folders.json", [])
        if isinstance(solos, list) and not any(isinstance(i, dict) and i.get("name") == name for i in solos):
            solos.append({"name": name, "relpath": plan.relpath})
            save_json(series_dir / "solo_folders.json", solos)
        from hitcat.pretrained import tag_map_filename

        tm_path = series_dir / tag_map_filename(model_name)
        tm = load_json(tm_path, {})
        if isinstance(tm, dict):
            tm.setdefault("tag_to_solo", {})[plan.tag] = name
            tm.setdefault("solo_to_tag", {}).setdefault(name, plan.tag)
            save_json(tm_path, tm)
