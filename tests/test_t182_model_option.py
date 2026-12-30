# -*- coding: utf-8 -*-
"""t182u：較新的 tagger 只是選項；預設模型與 tag_map.json 不變，各模型的對照表分開放。"""
import json

from hitcat import pretrained
from hitcat.constants import DEFAULT_WD_TAGGER, PIXAI_MODELS


def test_default_model_unchanged():
    assert DEFAULT_WD_TAGGER == "SwinV2_v3"
    assert pretrained.tag_map_filename() == "tag_map.json"
    assert pretrained.tag_map_filename(DEFAULT_WD_TAGGER) == "tag_map.json"
    assert pretrained.tag_map_filename("pixai-v0.9") == "tag_map.pixai-v0.9.json"
    assert "pixai-v0.9" in PIXAI_MODELS


def test_tag_maps_are_per_model(tmp_path):
    d = tmp_path / "characters" / "HSR"
    d.mkdir(parents=True)
    (d / "tag_map.json").write_text(json.dumps({"tag_to_solo": {"kafka_(honkai:_star_rail)": "charV"}}), encoding="utf-8")
    (d / "tag_map.pixai-v0.9.json").write_text(json.dumps({"tag_to_solo": {"firefly_(honkai:_star_rail)": "charX2"}}), encoding="utf-8")
    assert pretrained.load_all_tag_maps(tmp_path)["HSR"] == {"kafka_(honkai:_star_rail)": "charV"}
    assert pretrained.load_all_tag_maps(tmp_path, "pixai-v0.9")["HSR"] == {"firefly_(honkai:_star_rail)": "charX2"}


def test_pixai_branch_uses_pixai_and_filters_threshold(monkeypatch):
    import imgutils.tagging as tg

    calls = {}

    def fake(path, model_name, thresholds, fmt):
        calls["m"] = model_name
        return {"1girl": 0.9}, {"firefly_(honkai:_star_rail)": 0.99, "sam_(honkai:_star_rail)": 0.2}

    monkeypatch.setattr(tg, "get_pixai_tags", fake)
    chars, gen = pretrained.predict_tags("x.png", threshold=0.45, model_name="pixai-v0.9")
    assert calls["m"] == "v0.9"
    assert chars == {"firefly_(honkai:_star_rail)": 0.99}
    assert gen == {"1girl": 0.9}


def test_pixai_tag_maps_have_no_cross_game_mappings():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "datasets" / "characters"
    p_hsr, p_gsh = root / "HSR" / "tag_map.pixai-v0.9.json", root / "原神" / "tag_map.pixai-v0.9.json"
    if not (p_hsr.exists() and p_gsh.exists()):
        return
    hsr = json.loads(p_hsr.read_text(encoding="utf-8"))["tag_to_solo"]
    gsh = json.loads(p_gsh.read_text(encoding="utf-8"))["tag_to_solo"]
    assert not any("genshin_impact" in t for t in hsr)   # 例：tartaglia 不能變成char_z2
    assert not any("star_rail" in t for t in gsh)        # 例：firefly 不能變成char_aa
    for bad in ("octane_(apex_legends)", "ara_haan", "alice_(alice_in_wonderland)", "elira_pendora"):
        assert bad not in hsr and bad not in gsh
    assert hsr["firefly_(honkai:_star_rail)"]
    assert hsr["boothill_(honkai:_star_rail)"]
