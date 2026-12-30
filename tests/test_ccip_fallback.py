"""比長相備援接進分類：用假的比對器，不下載模型。"""

import json
from pathlib import Path

import pytest

import hitcat.classify as classify
from hitcat.ccip_match import CcipGuess


class FakeMatcher:
    def __init__(self, name="charT", score=0.05):
        self.name = name
        self.score = score
        self.calls = []

    def match(self, image, series_ids):
        self.calls.append((Path(image).name, list(series_ids)))
        return CcipGuess(series_ids[0], self.name, self.score, [(self.name, self.score)], None)


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def env(tmp_path, monkeypatch):
    series_dir = tmp_path / "index" / "characters" / "原神"
    _write(series_dir / "tag_map.json", {"tag_to_solo": {"alhaitham_(genshin_impact)": "charA"}})
    _write(
        series_dir / "solo_folders.json",
        [
            {"name": "charA", "relpath": "catchAllA/charA(單人)"},
            {"name": "charT", "relpath": "單人/charT"},
        ],
    )
    _write(series_dir / "cp_map.json", {})
    source = tmp_path / "輸入"
    source.mkdir()
    (source / "known.png").write_bytes(b"x")
    (source / "unknown.png").write_bytes(b"x")

    def fake_tags(path, threshold=0.0, model_name=""):
        if Path(path).name == "known.png":
            return {"alhaitham_(genshin_impact)": 0.9}, {}
        return {}, {}

    monkeypatch.setattr(classify, "predict_tags", fake_tags)
    granary = tmp_path / "糧倉"
    return {"source": source, "index": tmp_path / "index", "roots": {"原神": granary}, "granary": granary}


def _run(env, **kwargs):
    return classify.run_pretrained_classification(
        source_dir=env["source"],
        series_roots=env["roots"],
        index_dir=env["index"],
        status_callback=lambda _msg: None,
        **kwargs,
    )


def _log(env):
    return {v["file_name"]: v for v in json.loads((env["source"] / "classification_log.json").read_text(encoding="utf-8")).values()}


def test_ccip_under_threshold_goes_to_solo_folder(env):
    matcher = FakeMatcher(score=0.05)
    _run(env, ccip_matcher=matcher, ccip_threshold=0.08)
    assert (env["granary"] / "單人" / "charT" / "unknown.png").exists()
    entry = _log(env)["unknown.png"]
    assert entry["method"] == "ccip"
    assert entry["ccip"]["accepted"] is True
    assert entry["route"] == "solo"


def test_ccip_above_threshold_stays_in_review(env):
    matcher = FakeMatcher(score=0.15)
    _run(env, ccip_matcher=matcher, ccip_threshold=0.08)
    assert (env["source"] / "待確認" / "unknown.png").exists()
    entry = _log(env)["unknown.png"]
    assert entry["route"] == "review"
    assert entry["method"] == "tagger"
    assert entry["ccip"]["accepted"] is False


def test_tagger_hit_does_not_call_ccip(env):
    matcher = FakeMatcher()
    _run(env, ccip_matcher=matcher)
    assert [name for name, _ in matcher.calls] == ["unknown.png"]
    assert (env["granary"] / "catchAllA" / "charA(單人)" / "known.png").exists()
    assert _log(env)["known.png"]["method"] == "tagger"


def test_no_ccip_flag_skips_matcher(env):
    matcher = FakeMatcher(score=0.01)
    _run(env, ccip_matcher=matcher, use_ccip=False)
    assert matcher.calls == []
    assert (env["source"] / "待確認" / "unknown.png").exists()
