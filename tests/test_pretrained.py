from hitcat.pretrained import infer_series, tags_to_cast


def test_tags_to_cast_uses_map_only():
    tags = {"nahida_(genshin_impact)": 0.9, "1girl": 0.8, "klee_(genshin_impact)": 0.2}
    cast, scored = tags_to_cast(tags, {"nahida_(genshin_impact)": "charE"})
    assert cast == ["charE"]
    assert "1girl" not in scored


def test_infer_series_single_game():
    series = infer_series(["charE", "charW"], {"charE": "原神", "charW": "原神", "charHsr": "HSR"})
    assert series == "原神"


def test_infer_series_mixed_is_none():
    assert infer_series(["charE", "charHsr"], {"charE": "原神", "charHsr": "HSR"}) is None