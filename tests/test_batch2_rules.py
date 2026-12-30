"""第二批規則：缺夾自動建、別名同一人、variantA、比長相限定作品、人工修正、分割。假 tagger／假比對器，不下載模型。"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import hitcat.classify as classify
from hitcat.folder_names import FOLDER_NAMES
from hitcat.batch_rules import parse_ccip_series
from hitcat.ccip_match import CcipGuess
from hitcat.report import build_report_html

RULES = {
    "原神": {
        "aliases": {"focalors_(genshin_impact)": "charB"},
        "same_person_markers": {"charB": ["focalors"]},
        "new_folder_min_score": 0.9,
        "ignore_tags": ["boo_tao"],
        "variant_folders": [
            {"name": "variantA", "relpath": "variantA", "base": "charQ", "base_relpath": "單人/regionC/charQ",
             "filename_markers": ["🍆", "variantMarker"], "ccip_margin": 0.03, "ccip_max": 0.15}
        ],
        "catalog": {
            "albedo_(genshin_impact)": ["charD", "regionA"],
            "wriothesley_(genshin_impact)": ["charS", "regionB"],
        },
    }
}


class FakeMatcher:
    """match / features / score_folder / match_feature 都是假的。"""

    def __init__(self, general=("charT", 0.2), variant=0.2, base=0.2, crop_answers=None):
        self.general = general
        self.variant = variant
        self.base = base
        self.crop_answers = list(crop_answers or [])
        self.calls = []

    def match(self, image, series_ids):
        self.calls.append(("match", Path(image).name, list(series_ids)))
        name, score = self.general
        return CcipGuess(series_ids[0], name, score, [(name, score)], None)

    def features(self, image):
        return np.zeros(4, dtype=np.float32)

    def score_folder(self, query, key, folder):
        self.calls.append(("score_folder", key))
        return self.variant if key == "variantA" else self.base

    def match_feature(self, query, series_ids, names=None):
        self.calls.append(("match_feature", tuple(names or ())))
        name, score = self.crop_answers.pop(0) if self.crop_answers else ("?", 0.5)
        return CcipGuess(series_ids[0], name, score, [(name, score)], None)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    series_dir = tmp_path / "index" / "characters" / "原神"
    _write(series_dir / "tag_map.json", {"tag_to_solo": {
        "furina_(genshin_impact)": "charB", "cyno_(genshin_impact)": "charQ",
        "kaveh_(genshin_impact)": "charC", "tartaglia_(genshin_impact)": "charO(別名O)"}})
    _write(series_dir / "solo_folders.json", [
        {"name": "charB", "relpath": "單人/regionB/charB"},
        {"name": "charQ", "relpath": "單人/regionC/charQ"},
        {"name": "charC", "relpath": "單人/regionC/charC"},
        {"name": "charR", "relpath": "單人/regionJ/charR"},
        {"name": "charS", "relpath": "單人/regionB/charS"},
        {"name": "charO(別名O)", "relpath": "單人/regionI/charO(別名O)"},
        {"name": "charT", "relpath": "單人/charT"},
    ])
    _write(series_dir / "cp_map.json", {})
    rules = tmp_path / "routing_rules.json"
    _write(rules, RULES)
    granary = tmp_path / "糧倉"
    for rel in ("單人/regionB/charB", "單人/regionC/charQ", "單人/regionC/charC", "單人/regionJ/charR", "單人/regionB/charS", "variantA"):
        (granary / rel).mkdir(parents=True)
    source = tmp_path / "第二批"
    source.mkdir()
    answers: dict[str, tuple[dict, dict]] = {}

    def fake_tags(path, threshold=0.0, model_name=""):
        return answers.get(Path(path).name, ({}, {}))

    monkeypatch.setattr(classify, "predict_tags", fake_tags)
    return {"source": source, "index": tmp_path / "index", "roots": {"原神": granary}, "granary": granary,
            "rules": rules, "answers": answers, "tmp": tmp_path}


def _img(env, name, size=(40, 40)):
    Image.new("RGB", size, (200, 100, 50)).save(env["source"] / name)


def _run(env, **kw):
    kw.setdefault("rules_path", env["rules"])
    kw.setdefault("ccip_matcher", FakeMatcher())
    return classify.run_pretrained_classification(
        source_dir=env["source"], series_roots=env["roots"], index_dir=env["index"],
        status_callback=lambda _m: None, recursive=False, **kw)


def _log(env, dry=False, out=None):
    folder = out or env["source"]
    name = "classification_dryrun_log.json" if dry else "classification_log.json"
    return {v["file_name"]: v for v in json.loads((folder / name).read_text(encoding="utf-8")).values()}


def test_parse_ccip_series():
    assert parse_ccip_series("all") is None
    assert parse_ccip_series(None) is None
    assert parse_ccip_series("原神") == ["原神"]
    assert parse_ccip_series("星鐵,絕區零") == ["HSR", "ZZZ"]


def test_ccip_series_limits_matcher(env):
    _img(env, "a.png")
    env["roots"]["HSR"] = env["tmp"] / "granaryHsr"
    m = FakeMatcher()
    _run(env, ccip_matcher=m, ccip_series=["原神"], dry_run=True, log_dir=env["tmp"] / "out")
    assert ("match", "a.png", ["原神"]) in m.calls


def test_confident_unmapped_tag_plans_new_folder_and_skips_ccip(env):
    _img(env, "bro.png")
    env["answers"]["bro.png"] = ({"albedo_(genshin_impact)": 0.96}, {"1boy": 0.99})
    m = FakeMatcher(general=("charU", 0.05))
    out = env["tmp"] / "out"
    _run(env, ccip_matcher=m, dry_run=True, log_dir=out)
    e = _log(env, dry=True, out=out)["bro.png"]
    assert e["cast"] == ["charD"] and e["route"] == "solo"
    assert e["destination"].endswith(str(Path(FOLDER_NAMES["new_folder_container"]) / "regionA" / "charD" / "bro.png"))
    assert e["new_folder"]
    assert not any(c[0] == "match" for c in m.calls)  # CCIP 不能蓋過有把握的 tag
    assert not (env["granary"] / FOLDER_NAMES["new_folder_container"]).exists()  # 預演不建夾
    html, stats = build_report_html(json.loads((out / "classification_dryrun_log.json").read_text(encoding="utf-8")))
    assert "會新建的資料夾" in html and stats["new_folders"]


def test_unmapped_tag_below_threshold_not_planned(env):
    _img(env, "low.png")
    env["answers"]["low.png"] = ({"albedo_(genshin_impact)": 0.7}, {"1boy": 0.99})
    out = env["tmp"] / "out"
    _run(env, dry_run=True, log_dir=out)
    e = _log(env, dry=True, out=out)["low.png"]
    assert "charD" not in e["cast"] and "new_folder" not in e


def test_catalog_maps_to_existing_folder(env):
    _img(env, "w.png")
    env["answers"]["w.png"] = ({"wriothesley_(genshin_impact)": 0.95}, {"1boy": 0.99})
    _run(env)
    assert (env["granary"] / "單人" / "regionB" / "charS" / "w.png").exists()
    assert "new_folder" not in _log(env)["w.png"]


def test_real_run_creates_folder_and_updates_index(env):
    _img(env, "bro.png")
    env["answers"]["bro.png"] = ({"albedo_(genshin_impact)": 0.96}, {"1boy": 0.99})
    _run(env)
    assert (env["granary"] / FOLDER_NAMES["new_folder_container"] / "regionA" / "charD" / "bro.png").exists()
    idx = env["index"] / "characters" / "原神"
    solos = json.loads((idx / "solo_folders.json").read_text(encoding="utf-8"))
    assert {"name": "charD", "relpath": f"{FOLDER_NAMES['new_folder_container']}/regionA/charD"} in solos
    assert json.loads((idx / "tag_map.json").read_text(encoding="utf-8"))["tag_to_solo"]["albedo_(genshin_impact)"] == "charD"


def test_focalors_alias_counts_as_furina_solo(env):
    _img(env, "f.png")
    env["answers"]["f.png"] = ({"furina_(genshin_impact)": 0.99, "focalors_(genshin_impact)": 0.8}, {"2girls": 0.95})
    _run(env)
    assert (env["granary"] / "單人" / "regionB" / "charB" / "f.png").exists()


def test_focalors_filename_marker_counts_as_same_person(env):
    _img(env, "#Furina #Focalors.png")
    env["answers"]["#Furina #Focalors.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    _run(env)
    assert (env["granary"] / "單人" / "regionB" / "charB" / "#Furina #Focalors.png").exists()


def test_two_girls_without_alias_still_review(env):
    _img(env, "duo.png")
    env["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    _run(env, person_detector=lambda img: [])  # 假人物框：不載入真的偵測模型
    assert (env["source"] / "待確認" / "duo.png").exists()


def test_nasu_filename_marker_beats_no_humans_guard(env):
    _img(env, "副産物🍆.png")
    env["answers"]["副産物🍆.png"] = ({"cyno_(genshin_impact)": 0.72}, {"no_humans": 0.84})
    _run(env)
    assert (env["granary"] / "variantA" / "副産物🍆.png").exists()
    assert _log(env)["副産物🍆.png"]["method"] == "variant"


def test_nasu_ccip_margin(env):
    _img(env, "a.png")
    env["answers"]["a.png"] = ({"cyno_(genshin_impact)": 0.99}, {"1boy": 0.9})
    _run(env, ccip_matcher=FakeMatcher(variant=0.10, base=0.15))
    assert (env["granary"] / "variantA" / "a.png").exists()
    assert _log(env)["a.png"]["variant"]["via"] == "ccip"


def test_nasu_ccip_small_gap_keeps_cyno(env):
    _img(env, "c.png")
    env["answers"]["c.png"] = ({"cyno_(genshin_impact)": 0.99}, {"1boy": 0.9})
    _run(env, ccip_matcher=FakeMatcher(variant=0.12, base=0.13))
    assert (env["granary"] / "單人" / "regionC" / "charQ" / "c.png").exists()


def test_corrections_ready_override(env):
    _img(env, "休息.png")
    env["answers"]["休息.png"] = ({"furina_(genshin_impact)": 0.99}, {"1girl": 0.9, "1boy": 0.9})
    corr = env["tmp"] / "corr.json"
    target = env["granary"] / "單人" / "regionB" / "charB"
    _write(corr, {"corrections": [{"file": "休息.png", "dest": str(target), "status": "ready"},
                                  {"file": "x.png", "dest": None, "status": "need_folder"}]})
    _run(env, corrections_path=corr)
    assert (target / "休息.png").exists()
    e = _log(env)["休息.png"]
    assert e["route"] == "manual" and e["auto_plan"]["route"] == "review"


def _boxes(n):
    return lambda img: [((i * 10, 0, i * 10 + 10, 40), 0.9) for i in range(n)]


def test_corrections_split_saves_crops_and_keeps_original(env):
    _img(env, "RAVEX.png")
    env["answers"]["RAVEX.png"] = ({"kaveh_(genshin_impact)": 0.71}, {})
    corr = env["tmp"] / "corr.json"
    _write(corr, {"corrections": [{"file": "RAVEX.png", "split": ["charC", "charR"], "status": "split"}]})
    m = FakeMatcher(crop_answers=[("charR", 0.05), ("charC", 0.07), ("charC", 0.2), ("charR", 0.09)])
    _run(env, ccip_matcher=m, corrections_path=corr, person_detector=_boxes(4))
    assert (env["source"] / "RAVEX.png").exists()  # 原圖留著
    assert sorted(p.name for p in (env["granary"] / "單人" / "regionJ" / "charR").iterdir()) == ["RAVEX__split0.png", "RAVEX__split3.png"]
    assert [p.name for p in (env["granary"] / "單人" / "regionC" / "charC").iterdir()] == ["RAVEX__split1.png"]
    e = _log(env)["RAVEX.png"]
    assert e["route"] == "split" and sum(c["accepted"] for c in e["split"]) == 3
    assert ("match_feature", ("charC", "charR")) in m.calls


def test_split_dry_run_writes_previews_only(env):
    _img(env, "RAVEX.png")
    corr = env["tmp"] / "corr.json"
    _write(corr, {"corrections": [{"file": "RAVEX.png", "split": ["charC", "charR"], "status": "split"}]})
    out = env["tmp"] / "out"
    m = FakeMatcher(crop_answers=[("charR", 0.05), ("charC", 0.07)])
    _run(env, ccip_matcher=m, corrections_path=corr, person_detector=_boxes(2), dry_run=True, log_dir=out)
    assert not any((env["granary"] / "單人" / "regionJ" / "charR").iterdir())
    assert len(list((out / "分割預覽").iterdir())) == 2
    html, stats = build_report_html(json.loads((out / "classification_dryrun_log.json").read_text(encoding="utf-8")))
    assert stats["split"] == 1 and "分割" in html


def test_auto_split_skips_ordinary_duo(env):
    _img(env, "duo.png")
    env["answers"]["duo.png"] = ({"kaveh_(genshin_impact)": 0.9, "cyno_(genshin_impact)": 0.9}, {"2boys": 0.9})
    m = FakeMatcher(crop_answers=[("charC", 0.05), ("charQ", 0.05)])
    _run(env, ccip_matcher=m, person_detector=_boxes(2))
    assert (env["source"] / "待確認" / "duo.png").exists()
    assert _log(env)["duo.png"]["split_attempt"]["figures"] == 2


def test_auto_split_design_sheet(env):
    _img(env, "sheet.png")
    env["answers"]["sheet.png"] = ({"kaveh_(genshin_impact)": 0.9, "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    m = FakeMatcher(crop_answers=[("charC", 0.05), ("charQ", 0.06), ("charC", 0.3), ("charQ", 0.4)])
    _run(env, ccip_matcher=m, person_detector=_boxes(4))
    assert (env["granary"] / "單人" / "regionC" / "charC" / "sheet__split0.png").exists()
    assert (env["source"] / "sheet.png").exists()


def test_unlisted_confident_tag_goes_to_review_without_ccip(env):
    _img(env, "n.png")
    env["answers"]["n.png"] = ({"nilou_(genshin_impact)": 0.95}, {"1girl": 0.99})
    m = FakeMatcher(general=("charT", 0.01))
    _run(env, ccip_matcher=m)
    assert (env["source"] / "待確認" / "n.png").exists()
    e = _log(env)["n.png"]
    assert "nilou_(genshin_impact)" in e["unlisted_tags"] and "名冊" in e["reason"]
    assert not any(c[0] == "match" for c in m.calls)


def test_mascot_tag_is_ignored(env):
    _img(env, "h.png")
    env["answers"]["h.png"] = ({"furina_(genshin_impact)": 0.99, "boo_tao": 0.95}, {"1girl": 0.99})
    _run(env)
    assert (env["granary"] / "單人" / "regionB" / "charB" / "h.png").exists()


def test_nasu_ccip_needs_close_enough(env):
    _img(env, "far.png")
    env["answers"]["far.png"] = ({"cyno_(genshin_impact)": 0.99}, {"1boy": 0.9})
    _run(env, ccip_matcher=FakeMatcher(variant=0.21, base=0.28))
    assert (env["granary"] / "單人" / "regionC" / "charQ" / "far.png").exists()
