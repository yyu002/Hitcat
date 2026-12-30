"""人數檢查：認出的角色比畫面人數少就不進單人夾。全用假的 tagger／比對器。"""

import json
from pathlib import Path

import pytest

import hitcat.classify as classify
from hitcat.ccip_match import CcipGuess
from hitcat.pretrained import estimate_person_count
from hitcat.router import RouteDecision, apply_person_guard, person_guard_reason


class FakeMatcher:
    def __init__(self, name="charR", score=0.03):
        self.name, self.score, self.calls = name, score, []

    def match(self, image, series_ids):
        self.calls.append(Path(image).name)
        return CcipGuess(series_ids[0], self.name, self.score, [(self.name, self.score)], None)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    series_dir = tmp_path / "index" / "characters" / "原神"
    _write(series_dir / "tag_map.json", {"tag_to_solo": {"furina_(genshin_impact)": "charB"}})
    _write(series_dir / "solo_folders.json", [{"name": "charB", "relpath": "單人/charB"}, {"name": "charR", "relpath": "單人/charR"}])
    _write(series_dir / "cp_map.json", {})
    source = tmp_path / "輸入"
    source.mkdir()
    general_by_name = {}

    def add(name, general, chars=None):
        (source / name).write_bytes(b"x")
        general_by_name[name] = (chars or {}, general)

    def fake_tags(path, threshold=0.0, model_name=""):
        return general_by_name[Path(path).name]

    monkeypatch.setattr(classify, "predict_tags", fake_tags)
    granary = tmp_path / "糧倉"
    return {"source": source, "index": tmp_path / "index", "roots": {"原神": granary}, "granary": granary, "add": add}


def _run(env, **kw):
    classify.run_pretrained_classification(
        source_dir=env["source"], series_roots=env["roots"], index_dir=env["index"], status_callback=lambda _m: None, **kw
    )
    log = json.loads((env["source"] / "classification_log.json").read_text(encoding="utf-8"))
    return {v["file_name"]: v for v in log.values()}


def test_duo_tags_with_one_known_character_goes_to_review(env):
    env["add"]("duo.png", {"2girls": 0.98, "multiple_girls": 0.98}, {"furina_(genshin_impact)": 0.8})
    log = _run(env, use_ccip=False)
    # 使用者規則：作品已知也一樣，待確認留在來源資料夾，糧倉裡不會有待確認
    assert (env["source"] / "待確認" / "duo.png").exists()
    assert not (env["granary"] / "待確認").exists()
    assert log["duo.png"]["route"] == "review"
    assert "人數" in log["duo.png"]["reason"]
    assert log["duo.png"]["person_count"] == 2


def test_one_girl_with_one_known_character_goes_to_solo(env):
    env["add"]("solo.png", {"1girl": 0.99, "solo": 0.95}, {"furina_(genshin_impact)": 0.99})
    log = _run(env, use_ccip=False)
    assert (env["granary"] / "單人" / "charB" / "solo.png").exists()
    assert log["solo.png"]["person_count"] == 1


def test_ccip_accepted_but_two_boys_stays_in_review(env):
    env["add"]("boys.png", {"2boys": 0.9, "multiple_boys": 0.9})
    log = _run(env, ccip_matcher=FakeMatcher(score=0.03))
    assert (env["source"] / "待確認" / "boys.png").exists()
    entry = log["boys.png"]
    assert entry["ccip"]["accepted"] is False
    assert "人數" in entry["ccip"]["blocked"] and "人數" in entry["reason"]


def test_no_humans_with_known_character_goes_to_review(env):
    env["add"]("odd.png", {"no_humans": 0.91}, {"furina_(genshin_impact)": 0.8})
    log = _run(env, use_ccip=False)
    assert log["odd.png"]["route"] == "review"


def test_no_review_folder_ever_created_under_granary(env):
    # 各種會進待確認的情況：人數擋下、no_humans、比長相未過門檻、比長相被人數擋、沒有角色
    env["add"]("duo.png", {"2girls": 0.98}, {"furina_(genshin_impact)": 0.8})
    env["add"]("odd.png", {"no_humans": 0.91}, {"furina_(genshin_impact)": 0.8})
    env["add"]("boys.png", {"2boys": 0.9})
    log = _run(env, ccip_matcher=FakeMatcher(score=0.03))
    assert not any(p.name == "待確認" for p in env["granary"].rglob("*")) if env["granary"].exists() else True
    for name in ("duo.png", "odd.png", "boys.png"):
        dest = Path(log[name]["destination"])
        assert dest.parent == env["source"] / "待確認", name


def test_estimate_person_count_rules():
    assert estimate_person_count({"1girl": 0.99, "1boy": 0.97}) == (2, {"1girl": 0.99, "1boy": 0.97})
    assert estimate_person_count({"2girls": 0.57, "1girl": 0.44})[0] is None  # 都沒過 0.6
    assert estimate_person_count({"6+girls": 0.8})[0] == 6
    assert estimate_person_count({"multiple_boys": 0.7, "1girl": 0.9})[0] == 3
    assert estimate_person_count({})[0] is None


def test_guard_keeps_exact_cp_and_uses_catch_all():
    cp = RouteDecision("cp", "cpPairK", "出演完全符合已知 CP")
    assert apply_person_guard(cp, ["charAn", "charB"], person_guard_reason(2, 2, False)) is cp
    solo = RouteDecision("solo", "charA", "單人")
    moved = apply_person_guard(solo, ["charA"], person_guard_reason(1, 2, False), {"charA": "catchAllA"})
    assert moved.kind == "catch_all" and moved.dest_relpath == "catchAllA"
