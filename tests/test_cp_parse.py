from hitcat.dataset_index import looks_like_cp_name, parse_cp_members


def test_parse_plus():
    members = parse_cp_members("charE+別名N", ["charE", "別名N", "charW"])
    assert members == ["charE", "別名N"]


def test_parse_without_separator():
    members = parse_cp_members("charE別名N", ["charE", "別名N"])
    assert members == ["charE", "別名N"]


def test_longer_name_wins():
    members = parse_cp_members("charW+charShort", ["charShort", "charW"])
    assert members == ["charW", "charShort"]


def test_solo_is_not_cp():
    assert parse_cp_members("charE", ["charE", "別名N"]) is None


def test_looks_like_cp():
    assert looks_like_cp_name("A+B")
    assert not looks_like_cp_name("charE")
