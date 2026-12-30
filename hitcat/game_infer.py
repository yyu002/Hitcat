"""混合作品推論與同作者成對單人圖 CP 推論。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from hitcat.constants import (
    DEFAULT_CCIP_ACCEPT,
    DEFAULT_CROSS_GAME_BAD_CCIP,
    DEFAULT_CROSS_GAME_CCIP_MARGIN,
    DEFAULT_CROSS_GAME_LOW_TAGGER,
    DEFAULT_CROSS_GAME_MAX_SCORE,
    REVIEW_FOLDER,
)
from hitcat.filename_rule import pair_group_key
from hitcat.io_util import long_path, unique_destination


def verify_series_with_ccip(
    file_path: Path,
    series_id: str,
    tagger_cast: list[str],
    tagger_scores: dict[str, float],
    matcher: Any,
    all_series: list[str],
    ccip_threshold: float = DEFAULT_CCIP_ACCEPT,
) -> tuple[str | None, dict[str, Any]]:
    """無檔名作品鎖定時，用跨作品 CCIP 驗證 tagger 猜出的作品是否可信。

    回傳 (驗證後的作品 id 或 None, 診斷資訊 dict)。
    """
    if len(all_series) < 2 or series_id not in all_series:
        return series_id, {}
    q = matcher.features(long_path(file_path))
    per_game: dict[str, tuple[str, float]] = {}
    for sid in all_series:
        g = matcher.match_feature(q, [sid])
        if g is not None:
            per_game[sid] = (g.name, float(g.score))
    if series_id not in per_game:
        return series_id, {"per_game": {k: [v[0], round(v[1], 4)] for k, v in per_game.items()}}

    cur_name, cur_best = per_game[series_id]
    others = [(sid, nm, sc) for sid, (nm, sc) in per_game.items() if sid != series_id]
    other_sid, other_name, other_best = min(others, key=lambda x: x[2]) if others else (None, None, 9.0)

    cast_best: float | None = None
    if tagger_cast:
        g_cast = matcher.match_feature(q, [series_id], list(dict.fromkeys(tagger_cast)))
        if g_cast is not None:
            cast_best = float(g_cast.score)

    max_tagger = max((float(tagger_scores.get(n, 0.0)) for n in tagger_cast), default=0.0)
    detail: dict[str, Any] = {
        "tagger_series": series_id,
        "max_tagger_score": round(max_tagger, 4),
        "cast_ccip": round(cast_best, 4) if cast_best is not None else None,
        "per_game": {k: [v[0], round(v[1], 4)] for k, v in per_game.items()},
        "rejected": False,
    }

    # 規則 1：另一作品的 CCIP 最佳角色比 tagger 猜的作品更像，且 tagger 猜的角色 CCIP 沒過門檻
    if (
        other_sid is not None
        and (cur_best - other_best) >= 0.01
        and other_best <= DEFAULT_CROSS_GAME_MAX_SCORE
        and (cast_best is None or cast_best > ccip_threshold)
    ):
        detail["rejected"] = True
        detail["reason"] = (
            f"作品不確定：看圖 tagger 猜 {series_id}（{'、'.join(tagger_cast)}），"
            f"但比長相更像 {other_sid}/{other_name}（{other_best:.3f} vs {series_id}/{cur_name} {cur_best:.3f}）"
        )
        return None, detail

    # 規則 2：tagger 本身信心偏低，且 CCIP 跟 tagger 猜的角色差非常遠
    if (
        max_tagger < DEFAULT_CROSS_GAME_LOW_TAGGER
        and (cast_best is None or cast_best > DEFAULT_CROSS_GAME_BAD_CCIP)
    ):
        detail["rejected"] = True
        detail["reason"] = (
            f"作品與角色信心不足：tagger 猜 {series_id}（最高 {max_tagger:.2f}），"
            f"但比長相差距過大（{cast_best:.3f}）" if cast_best is not None else
            f"作品與角色信心不足：tagger 猜 {series_id}（最高 {max_tagger:.2f}）"
        )
        return None, detail

    return series_id, detail


def match_ccip_across_games(
    file_path: Path,
    matcher: Any,
    all_series: list[str],
    ccip_threshold: float = DEFAULT_CCIP_ACCEPT,
    min_game_margin: float = DEFAULT_CROSS_GAME_CCIP_MARGIN,
) -> tuple[Any | None, str | None, dict[str, Any]]:
    """跨作品 CCIP 比對。回傳 (best_guess, ambiguous_reason_or_None, per_game_summary)。"""
    q = matcher.features(long_path(file_path))
    guesses = []
    for sid in all_series:
        g = matcher.match_feature(q, [sid])
        if g is not None:
            guesses.append(g)
    if not guesses:
        return None, None, {}
    guesses.sort(key=lambda g: g.score)
    best = guesses[0]
    summary = {g.series: [g.name, round(float(g.score), 4)] for g in guesses}
    ambiguous: str | None = None
    if len(guesses) >= 2 and best.score <= ccip_threshold:
        second = guesses[1]
        if (second.score - best.score) < min_game_margin:
            ambiguous = (
                f"跨作品比長相接近（{best.series}/{best.name} {best.score:.3f} vs "
                f"{second.series}/{second.name} {second.score:.3f}），無法確定作品"
            )
    return best, ambiguous, summary


def apply_paired_cp_inference(
    log_data: dict[str, dict[str, Any]],
    cp_lookups: dict[str, dict[frozenset[str], str]],
    dest_relpaths_by_series: dict[str, dict[str, str]],
    dest_dirs: dict[str, Path],
    dry_run: bool = True,
    emit_status=None,
) -> int:
    """批次後處理：同作者／同組連號檔名的成對單人圖，若檔名帶 CP 合稱且各自看圖認出不同成員、
    合起來正好組成已知 CP 夾，則推論歸到該 CP 夾並標註 paired_cp_inferred=True。"""
    groups: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    for file_key, entry in log_data.items():
        if entry.get("duplicate_of") or entry.get("paired_cp_inferred"):
            continue
        sid = entry.get("series")
        if not sid or sid not in dest_dirs:
            continue
        if entry.get("route") not in ("solo", "chibi", "review"):
            continue
        fhits = entry.get("filename_hits") or []
        if not any(h.get("ship") for h in fhits):
            continue
        gkey = pair_group_key(entry.get("file_name", ""))
        if not gkey:
            continue
        groups.setdefault((sid, gkey), []).append((file_key, entry))

    updated = 0
    for (sid, _gkey), members in groups.items():
        if len(members) < 2:
            continue
        lookup = cp_lookups.get(sid) or {}
        relpaths = dest_relpaths_by_series.get(sid) or {}
        identified: list[tuple[str, dict[str, Any], str]] = []
        for fkey, entry in members:
            ch = None
            if entry.get("route") in ("solo", "chibi") and len(entry.get("cast") or []) == 1:
                ch = entry["cast"][0]
            elif entry.get("pair_candidate_char"):
                ch = entry["pair_candidate_char"]
            if ch:
                identified.append((fkey, entry, ch))
        chars = frozenset(ch for _, _, ch in identified)
        if len(chars) < 2 or len(identified) != len(members):
            continue
        cp_folder = lookup.get(chars)
        if not cp_folder:
            continue
        cp_rel = relpaths.get(cp_folder, cp_folder)
        dest_folder = dest_dirs[sid] / cp_rel
        if not dest_folder.is_dir():
            continue
        peer_names = [e.get("file_name", "") for _, e, _ in identified]
        char_label = "＋".join(sorted(chars))
        for _fkey, entry, ch in identified:
            old_dest = entry.get("destination")
            new_dest = dest_folder / entry["file_name"]
            if not dry_run and old_dest and Path(old_dest).exists() and Path(old_dest) != new_dest:
                target = unique_destination(dest_folder, Path(old_dest))
                shutil.move(long_path(Path(old_dest)), long_path(target))
                new_dest = target
            entry["paired_cp_inferred"] = True
            entry["paired_with"] = [n for n in peer_names if n != entry.get("file_name")]
            entry["paired_char"] = ch
            entry["route"] = "cp"
            entry["cast"] = sorted(chars)
            entry["destination"] = str(new_dest)
            entry["reason"] = f"同作者成對單人圖推論（此圖為{ch}，與同組圖合為 {char_label}）→ {cp_folder}"
            updated += 1
        if emit_status:
            emit_status(f"  同作者成對推論：{len(identified)} 張（{char_label}）→ {sid}/{cp_rel}")
    return updated
