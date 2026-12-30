from hitcat.router import build_cp_lookup, route_cast


def test_solo_goes_to_character_folder():
    decision = route_cast(["charE"], {"charE", "別名N"}, {})
    assert decision.kind == "solo"
    assert decision.folder_name == "charE"


def test_exact_cp_only():
    lookup = build_cp_lookup({"charE+別名N": ["charE", "別名N"]})
    decision = route_cast(["別名N", "charE"], {"charE", "別名N"}, lookup)
    assert decision.kind == "cp"
    assert decision.folder_name == "charE+別名N"


def test_three_people_without_exact_cp_go_review():
    lookup = build_cp_lookup({"charE+別名N": ["charE", "別名N"]})
    decision = route_cast(["charE", "別名N", "charN"], {"charE", "別名N", "charN"}, lookup)
    assert decision.kind == "review"
    assert decision.folder_name == "待確認"


def test_solo_goes_to_nested_relpath():
    decision = route_cast(
        ["charE"],
        {"charE", "別名N"},
        {},
        dest_relpaths={"charE": "solo/regionC/charE"},
    )
    assert decision.kind == "solo"
    assert decision.dest_relpath == "solo/regionC/charE"


def test_empty_cast_is_review():
    decision = route_cast([], {"charE"}, {})
    assert decision.kind == "review"


HUB = {
    "solo": {"charA", "charC"},
    "chibi_folders": {"charA": "catchAllA/chibiA"},
    "catch_all_folders": {"charA": "catchAllA"},
    "dest_relpaths": {"charA": "catchAllA/charA(單人)", "cpPairA": "catchAllA/cpPairA"},
}


def _route(cast, is_chibi=False):
    lookup = build_cp_lookup({"cpPairA": {"members": ["charA", "charC"], "relpath": "catchAllA/cpPairA"}})
    return route_cast(
        cast,
        HUB["solo"],
        lookup,
        dest_relpaths=HUB["dest_relpaths"],
        chibi_folders=HUB["chibi_folders"],
        is_chibi=is_chibi,
        catch_all_folders=HUB["catch_all_folders"],
    )


def test_chibi_solo_goes_to_chibi_folder():
    assert _route(["charA"], is_chibi=True).dest_relpath == "catchAllA/chibiA"
    assert _route(["charA"]).dest_relpath == "catchAllA/charA(單人)"


def test_chibi_without_chibi_folder_stays_solo():
    assert _route(["charC"], is_chibi=True).kind == "solo"


def test_known_cp_beats_catch_all():
    assert _route(["charC", "charA"]).dest_relpath == "catchAllA/cpPairA"


def test_unknown_group_with_hub_character_goes_to_hub():
    decision = _route(["charA", "charE"])
    assert decision.kind == "catch_all"
    assert decision.dest_relpath == "catchAllA"


def test_unknown_group_without_hub_character_is_review():
    assert _route(["charC", "charE"]).kind == "review"
