"""混合作品先判遊戲、單人誤判多人修正、同作者成對單人圖 CP 推論的單元測試。"""

from __future__ import annotations

from hitcat.folder_names import FOLDER_NAMES

import json
from pathlib import Path

import pytest
from PIL import Image

from hitcat import classify as classify_mod
from hitcat.ccip_match import CcipGuess
from hitcat.classify import run_pretrained_classification
from hitcat.filename_rule import (
    build_filename_index,
    infer_series_from_filename,
    match_filename_detail,
    pair_group_key,
)


def _write(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _make_img(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (180, 180, 180)).save(path)
    return path


class _MultiGameMatcher:
    def __init__(self, per_file_series=None, box_rankings=None, fn_rankings=None):
        self.per_file_series = per_file_series or {}
        self.box_rankings = list(box_rankings or [])
        self.fn_rankings = fn_rankings or {}
        self._box_i = 0

    def features(self, image):
        if isinstance(image, (str, Path)):
            return ("file", Path(image).name)
        return ("crop", self._box_i)

    def match(self, image, series_ids):
        q = self.features(image)
        best = None
        for sid in series_ids:
            g = self.match_feature(q, [sid])
            if g is not None and (best is None or g.score < best.score):
                best = g
        return best

    def match_feature(self, query, series_ids, names=None):
        kind, payload = query
        if kind == "crop":
            if self._box_i < len(self.box_rankings):
                rk = self.box_rankings[self._box_i]
                self._box_i += 1
                if names:
                    rk = [(n, s) for n, s in rk if n in names]
                if rk:
                    rk = sorted(rk, key=lambda kv: kv[1])
                    return CcipGuess(series_ids[0], rk[0][0], rk[0][1], rk, None)
            return None
        fname = payload
        if names and fname in self.fn_rankings:
            rk = [(n, s) for n, s in self.fn_rankings[fname] if n in names]
            if rk:
                rk = sorted(rk, key=lambda kv: kv[1])
                return CcipGuess(series_ids[0], rk[0][0], rk[0][1], rk, None)
        best = None
        for sid in series_ids:
            rk = (self.per_file_series.get(fname) or {}).get(sid)
            if not rk:
                continue
            if names:
                rk = [(n, s) for n, s in rk if n in names]
            if not rk:
                continue
            rk = sorted(rk, key=lambda kv: kv[1])
            cand = CcipGuess(sid, rk[0][0], rk[0][1], rk, None)
            if best is None or cand.score < best.score:
                best = cand
        return best


@pytest.fixture()
def mixed_env(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    gs = tmp_path / "granaryGenshin"
    hsr = tmp_path / "granaryHsr"
    for p in [
        gs / "solo/regionD/charL",
        gs / "solo/regionA/charK",
        gs / "catchAllA/cpPairA",
        hsr / "solo/regionF/charM",
        hsr / "solo/regionE/charH",
        hsr / "solo/regionE/charI",
        hsr / "solo/regionE/charG",
        hsr / str((FOLDER_NAMES.get("group_chibi") or {}).get("relpath") or "solo/group_chibi"),
        hsr / "catchAllB/charFSolo",
        hsr / "catchAllB/cpPairD",
        hsr / "cpPairB(char_f_char_g)",
        hsr / "cpPairC(char_h_char_i)",
    ]:
        p.mkdir(parents=True, exist_ok=True)

    idx = tmp_path / "datasets"
    _write(idx / "characters/原神/solo_folders.json", [
        {"name": "charL", "relpath": "solo/regionD/charL"},
        {"name": "charK", "relpath": "solo/regionA/charK"},
        {"name": "charA", "relpath": "catchAllA/charA(單人)"},
        {"name": "charC", "relpath": "solo/regionC/charC"},
    ])
    _write(idx / "characters/原神/cp_map.json", {
        "catchAllA/cpPairA": {"members": ["charA", "charC"], "relpath": "catchAllA/cpPairA"},
    })
    _write(idx / "characters/原神/tag_map.json", {"raiden_shogun": "charL", "alhaitham_(genshin_impact)": "charA", "kaveh_(genshin_impact)": "charC"})

    _write(idx / "characters/HSR/solo_folders.json", [
        {"name": "charM", "relpath": "solo/regionF/charM"},
        {"name": "charH", "relpath": "solo/regionE/charH"},
        {"name": "charI", "relpath": "solo/regionE/charI"},
        {"name": "charG", "relpath": "solo/regionE/charG"},
        {"name": "charF", "relpath": "catchAllB/charFSolo"},
    ])
    _write(idx / "characters/HSR/cp_map.json", {
        "cpPairB(char_f_char_g)": {"members": ["charF", "charG"], "relpath": "cpPairB(char_f_char_g)"},
        "catchAllB/cpPairD": {"members": ["charF", "charH"], "relpath": "catchAllB/cpPairD"},
        "cpPairC(char_h_char_i)": {"members": ["charH", "charI"], "relpath": "cpPairC(char_h_char_i)"},
    })
    _write(idx / "characters/HSR/tag_map.json", {"acheron_(honkai:_star_rail)": "charM"})

    aliases = {
        "原神": {
            "characters": {
                "charK": {"relpath": "solo/regionA/charK", "aliases": ["Dahlia", "charKJa"]},
                "charA": {"aliases": ["Alhaitham"]},
                "charC": {"aliases": ["Kaveh"]},
            }
        },
        "HSR": {
            "characters": {
                "charAb": {"aliases": ["charAb", "Dahlia", "charKJa"]},
                "charF": {"relpath": "catchAllB/charFSolo", "aliases": ["Phainon", "charFJa"]},
                "charG": {"relpath": "solo/regionE/charG", "aliases": ["Mydei"]},
                "charH": {"relpath": "solo/regionE/charH", "aliases": ["Anaxa"]},
                "charI": {"relpath": "solo/regionE/charI", "aliases": ["Aglaea"]},
            },
            "ships": {
                "anaglaea": ["charH", "charI"],
                "aglanaxa": ["charH", "charI"],
            },
        },
    }
    aliases_path = _write(tmp_path / "filename_aliases.json", aliases)

    answers = {}
    monkeypatch.setattr(classify_mod, "predict_tags", lambda p, threshold=0.45, model_name=None: answers.get(Path(p).name, ({}, {})))
    return {
        "tmp": tmp_path,
        "source": source,
        "roots": {"原神": gs, "HSR": hsr},
        "index": idx,
        "aliases_path": aliases_path,
        "answers": answers,
    }


def test_infer_series_from_filename_and_pair_key():
    assert infer_series_from_filename("foo #HonkaiStarRail.jpg") == "HSR"
    assert infer_series_from_filename("foo #崩壊スターレイル.jpg") == "HSR"
    assert infer_series_from_filename("foo #genshin #hsr.jpg") is None
    assert pair_group_key("Close up of this #anaglaea (1).jpg") == pair_group_key("Close up of this #anaglaea.jpg")
    assert pair_group_key("example__2026-05-21_19-02-14_6829.jpg") is None
    assert pair_group_key("1970538784988242339.jpg") is None


def test_filename_cross_game_conflict_goes_to_review(mixed_env):
    # P886/P887 & P1195 同名衝突：不盲目送原神
    _make_img(mixed_env["source"] / "More!#Phainon #Mydei #Kaveh #Alhaitham.jpg")
    _make_img(mixed_env["source"] / "charKJaさん.jpg")
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        use_ccip=False,
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    by_fn = {v["file_name"]: v for v in log.values()}
    assert by_fn["More!#Phainon #Mydei #Kaveh #Alhaitham.jpg"]["route"] == "review"
    assert by_fn["charKJaさん.jpg"]["route"] == "review"
    assert set(by_fn["charKJaさん.jpg"]["filename_series_conflict"]) == {"原神", "HSR"}


def test_cross_game_ccip_verify_blocks_wrong_game_tagger(mixed_env):
    # P722 情境：無檔名，tagger 誤猜 原神/charL，但 CCIP 顯示更像 HSR/charM → 送待確認，不進原神夾
    _make_img(mixed_env["source"] / "mystery_raiden.jpg")
    mixed_env["answers"]["mystery_raiden.jpg"] = ({"raiden_shogun": 0.93}, {"1girl": 0.99})
    m = _MultiGameMatcher(per_file_series={
        "mystery_raiden.jpg": {
            "HSR": [("charM", 0.134)],
            "原神": [("charL", 0.146)],
        }
    })
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        ccip_matcher=m,
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    e = next(iter(log.values()))
    assert e["route"] == "review"
    assert e["cross_game_verify"]["rejected"] is True


def test_partner_search_does_not_misclassify_solo_phainon_as_cp(mixed_env):
    # P394/P867/P1020/P1030 根因：charFSolo圖多個框，每個框都最像charF本人 → 維持charFSolo，不進cpPairD/厄敵
    _make_img(mixed_env["source"] / "solo #Phainon #HonkaiStarRail.jpg")
    mixed_env["answers"]["solo #Phainon #HonkaiStarRail.jpg"] = ({}, {"2boys": 0.94})
    m = _MultiGameMatcher(box_rankings=[
        [("charF", 0.05), ("charH", 0.09), ("charG", 0.15)],
        [("charF", 0.08), ("charG", 0.10), ("charH", 0.14)],
    ])
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        ccip_matcher=m,
        person_detector=lambda img: [((0, 0, 30, 30), 0.9), ((30, 0, 60, 30), 0.9)],
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    e = next(iter(log.values()))
    assert e["route"] == "solo"
    assert "charFSolo" in e["destination"]
    assert e["partner_search"]["found"] == []


def test_partner_search_still_finds_true_cp_partner(mixed_env):
    # P1204 情境：charG＋charF真雙人圖，其中一個框明顯更像charF → 進厄敵 CP 夾
    _make_img(mixed_env["source"] / "duo #Mydei #HonkaiStarRail.jpg")
    mixed_env["answers"]["duo #Mydei #HonkaiStarRail.jpg"] = ({}, {"2boys": 0.95})
    m = _MultiGameMatcher(box_rankings=[
        [("charG", 0.10), ("charF", 0.22)],
        [("charF", 0.09), ("charG", 0.21)],
    ])
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        ccip_matcher=m,
        person_detector=lambda img: [((0, 0, 30, 30), 0.9), ((30, 0, 60, 30), 0.9)],
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    e = next(iter(log.values()))
    assert e["route"] == "cp"
    assert "cpPairB(char_f_char_g)" in e["destination"]


def test_same_author_paired_solo_images_inferred_as_cp(mixed_env):
    # P420 + P421 情境：同組貼文 + ship tag + 兩張各自單人認出不同成員 → 推論進cpPair CP 夾
    f1 = "Close up of this #aglanaxa #anaglaea I want to dra (1).jpg"
    f2 = "Close up of this #aglanaxa #anaglaea I want to dra.jpg"
    _make_img(mixed_env["source"] / f1)
    _make_img(mixed_env["source"] / f2)
    mixed_env["answers"][f1] = ({}, {"1boy": 0.98})
    mixed_env["answers"][f2] = ({}, {"1girl": 0.98})
    m = _MultiGameMatcher(fn_rankings={
        f1: [("charH", 0.18), ("charI", 0.35)],
        f2: [("charI", 0.14), ("charH", 0.37)],
    })
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        ccip_matcher=m,
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    by_fn = {v["file_name"]: v for v in log.values()}
    for fn in (f1, f2):
        assert by_fn[fn]["route"] == "cp"
        assert by_fn[fn]["paired_cp_inferred"] is True
        assert "cpPairC(char_h_char_i)" in by_fn[fn]["destination"]


def test_hsr_multi_chibi_group_routes_to_series_chibi(mixed_env):
    if not isinstance(FOLDER_NAMES.get("group_chibi"), dict):
        pytest.skip("group_chibi 未設定時不啟用多人 Q 版群像規則")
    # P486 情境：HSR 多人 Q 版群像 (pc>=3) → solo/group_chibi
    _make_img(mixed_env["source"] / "chibiGroup #HonkaiStarRail.jpg")
    mixed_env["answers"]["chibiGroup #HonkaiStarRail.jpg"] = ({"acheron_(honkai:_star_rail)": 0.9}, {"chibi": 0.9, "4girls": 0.9})
    run_pretrained_classification(
        mixed_env["source"],
        mixed_env["roots"],
        mixed_env["index"],
        use_ccip=False,
        dry_run=True,
        filename_aliases_path=mixed_env["aliases_path"],
    )
    log = json.loads((mixed_env["source"] / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    e = next(iter(log.values()))
    assert e["route"] == "chibi"
    assert str(Path(str((FOLDER_NAMES.get("group_chibi") or {}).get("relpath") or "solo/group_chibi"))) in e["destination"] or Path(str((FOLDER_NAMES.get("group_chibi") or {}).get("relpath") or "solo/group_chibi")).name in e["destination"]
