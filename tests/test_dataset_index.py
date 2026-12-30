from pathlib import Path

from hitcat.dataset_index import character_sample_rows, index_series_root, match_members_in_text, resolve_members


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def test_index_solo_and_cp(tmp_path: Path) -> None:
    root = tmp_path / "granaryGenshin"
    _touch(root / "charE" / "a.jpg")
    _touch(root / "charE" / "b.jpg")
    _touch(root / "別名N" / "c.jpg")
    _touch(root / "別名N" / "d.jpg")
    _touch(root / "charE+別名N" / "e.jpg")
    _touch(root / "其他" / "junk.jpg")

    index = index_series_root("原神", root, min_images_warn=1)
    assert "charE" in index.characters
    assert "別名N" in index.characters
    assert index.cp_map["charE+別名N"]["members"] == ["charE", "別名N"]
    assert any(item["folder"] == "其他" for item in index.suspects)

    rows = character_sample_rows(index)
    paths = {row["relpath"]: row["characters"] for row in rows}
    assert paths["charE+別名N/e.jpg"] == ["charE", "別名N"]
    assert "其他/junk.jpg" not in paths


def test_index_nested_solo_container(tmp_path: Path) -> None:
    root = tmp_path / "granaryGenshin"
    _touch(root / "solo" / "regionC" / "charE" / "a.jpg")
    _touch(root / "solo" / "regionC" / "charE" / "b.jpg")
    _touch(root / "solo" / "regionC" / "charE" / "AI" / "ai.jpg")
    _touch(root / "solo" / "regionI" / "charN(別名N)" / "c.jpg")
    _touch(root / "solo" / "chibiGroup" / "chibi.jpg")
    _touch(root / "charNcharE" / "cp.jpg")
    _touch(root / "groupE" / "group.jpg")

    index = index_series_root("原神", root, min_images_warn=1)
    assert "charE" in index.characters
    assert "AI" not in index.characters
    assert "charN(別名N)" in index.characters
    assert "chibiGroup" not in index.characters
    assert "regionC" not in index.characters
    assert index.cp_map["charNcharE"]["members"] == ["charN(別名N)", "charE"]
    assert "groupE" not in index.cp_map

    rows = character_sample_rows(index)
    rels = {row["relpath"] for row in rows}
    assert "solo/regionC/charE/a.jpg" in rels
    assert "solo/regionC/charE/AI/ai.jpg" in rels
    assert "charNcharE/cp.jpg" in rels
    assert "solo/chibiGroup/chibi.jpg" not in rels
    assert "groupE/group.jpg" not in rels


def test_parenthetical_roster() -> None:
    solos = ["charC", "charU2", "charN(別名N)", "charE", "charR2", "charS2", "charP", "charX(別名X)"]
    members, unmatched = resolve_members("groupF(charC_charU2)", solos)
    assert members == ["charC", "charU2"]
    assert unmatched == []
    members, unmatched = resolve_members("groupE(charR2_charS2_charT2)", solos)
    assert members == ["charR2", "charS2"]
    assert unmatched == ["charT2"]
    members, unmatched = resolve_members("groupD(charP_別名X)", solos)
    assert members == ["charP", "charX(別名X)"]
    assert unmatched == []
    members, unmatched = resolve_members("groupG(charV_charW)", solos + ["charV", "charW"])
    assert members == ["charV", "charW"]


def test_alias_match_in_group_name() -> None:
    members = match_members_in_text("別名NcharE組", ["charN(別名N)", "charE", "charW"])
    assert members == ["charN(別名N)", "charE"]


ALHAITHAM_RULES = {
    "folders": {
        "catchAllA": {
            "character": "charA",
            "solo": "charA(單人)",
            "chibi": "chibiA",
            "cp": {"cpPairA": ["charA", "charC"], "cpPairF": ["charA", "配角"]},
            "skip": {"officialA": "官方圖"},
        }
    },
    "manual_tags": {"配角": "paimon_(genshin_impact)"},
}


def test_folder_rule_hub(tmp_path: Path) -> None:
    root = tmp_path / "granaryGenshin"
    _touch(root / "solo" / "regionC" / "charC" / "k.jpg")
    hub = root / "catchAllA"
    _touch(hub / "loose.jpg")
    _touch(hub / "charA(單人)" / "a.jpg")
    _touch(hub / "chibiA" / "q.jpg")
    _touch(hub / "cpPairA" / "cp.jpg")
    _touch(hub / "cpPairA" / "連載" / "cp2.jpg")
    _touch(hub / "cpPairF" / "p.jpg")
    _touch(hub / "officialA" / "o.jpg")
    _touch(hub / "新子夾" / "n.jpg")

    index = index_series_root("原神", root, min_images_warn=1, folder_rules=ALHAITHAM_RULES)
    assert "charA" in index.characters
    assert "配角" in index.characters
    assert index.cp_map["cpPairA"] == {"members": ["charA", "charC"], "relpath": "catchAllA/cpPairA"}
    assert index.chibi_folders == {"charA": "catchAllA/chibiA"}
    assert index.catch_all_folders == {"charA": "catchAllA"}
    assert index.manual_tags == {"配角": "paimon_(genshin_impact)"}
    assert not any(item["folder"] == "catchAllA" for item in index.suspects)
    assert any(item["folder"] == "新子夾" and item["reason"] == "規則夾裡沒寫到的子夾" for item in index.suspects)

    rows = {row["relpath"]: row["characters"] for row in character_sample_rows(index)}
    assert rows["catchAllA/charA(單人)/a.jpg"] == ["charA"]
    assert rows["catchAllA/chibiA/q.jpg"] == ["charA"]
    assert rows["catchAllA/cpPairA/連載/cp2.jpg"] == ["charA", "charC"]
    assert "catchAllA/loose.jpg" not in rows
    assert "catchAllA/officialA/o.jpg" not in rows
    assert "catchAllA/新子夾/n.jpg" not in rows
