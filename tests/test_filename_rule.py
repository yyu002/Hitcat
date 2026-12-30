"""檔名規則＋配角規則。假 tagger／假比對器／假人物框，不下載模型。"""

import json
import unicodedata

import pytest

from hitcat.filename_rule import build_filename_index, match_filename, minor_figures_only, normalize
from test_batch2_rules import FakeMatcher, _img, _log, _run, _write, env  # noqa: F401  (env 是 fixture)

CFG = {
    "原神": {
        "hashtag_only": ["mika"],
        "characters": {
            "charK": {"relpath": "單人/regionA/charK", "aliases": ["Dahlia", "charKJa", "がき", "charK"]},
            "charAg": {"relpath": "單人/regionH/charAg", "aliases": ["Ifa", "charCJa"]},
            "charQ": {"aliases": ["Cyno", "charQJa"]},
            "charC": {"aliases": ["Kaveh", "charCJa2"]},
            "charB": {"aliases": ["Furina", "charBJa"]},
            "charR": {"aliases": ["Flins"]},
            "charU": {"aliases": ["Mika"]},
            "charO(別名O)": {"aliases": ["Tartaglia", "別名O"]},
            "variantA": {"relpath": "variantA", "aliases": ["🍆", "variantMarker"]},
        },
        "absorbs": {"variantA": ["charQ"]},
        "cp_sets": {"cpPairI": [["charC", "charQ"]]},
    }
}


def _index(cfg=CFG, **kw):
    return build_filename_index(cfg, **kw)


def _names(file_name, index=None):
    return [h.name for h in match_filename(file_name, index or _index())]


# ---------- 比對（純函式）

def test_hashtag_english_and_japanese():
    assert _names("charKJaくんかわいい#GenshinImpact #Dahlia (1).jpg") == ["charK"]
    assert _names("😴❤#Ifa #Cacucu #GenshinImpact.jpg") == ["charAg"]
    assert _names("桃とcharCJa.jpg") == ["charAg"]


def test_case_fullwidth_and_nfd():
    assert _names("ＤＡＨＬＩＡ.png") == ["charK"]
    assert _names("＃ｉｆａ.png") == ["charAg"]
    nfd = unicodedata.normalize("NFD", "がき") + ".png"
    assert nfd != "がき.png"
    assert _names(nfd) == ["charK"]
    assert normalize("Raiden_Shogun") == "raiden shogun"


def test_short_english_needs_boundary_or_hashtag():
    # 「ifa」夾在單字裡、「mika」不是 hashtag、cynosure 不是 cyno → 都不算
    assert _names("life_is_fair_selfie.png") == []
    assert _names("mikan and mika.png") == []
    assert _names("cynosure.png") == []
    assert _names("#Mika.png") == ["charU"]
    assert _names("I love Cyno!!.png") == ["charQ"]


def test_variant_absorbs_base_and_multiple_names():
    assert _names("charQJa🍆.png") == ["variantA"]
    assert set(_names("#Kaveh #Cyno.png")) == {"charC", "charQ"}


def test_tag_map_derives_english_names():
    idx = _index({}, tag_maps={"原神": {"wriothesley_(genshin_impact)": "charS", "raiden_shogun": "charL"}},
                 known_names={"原神": {"charS", "charL"}})
    assert [h.name for h in match_filename("SONNET #Wriothesley.jpg", idx)] == ["charS"]
    assert [h.name for h in match_filename("raidenshogun fanart.jpg", idx)] == ["charL"]


def test_minor_figure_area_threshold():
    big = ((0, 0, 30, 30), 0.9)  # 900
    ok, d = minor_figures_only([big, ((0, 0, 10, 29), 0.9)])  # 290 < 300
    assert ok and d["main_box"] == [0, 0, 30, 30]
    ok, _ = minor_figures_only([big, ((0, 0, 10, 30), 0.9)])  # 300 = 1/3 → 不算配角
    assert not ok
    ok, _ = minor_figures_only([big, ((0, 0, 20, 20), 0.1)])  # 分數太低的框不算
    assert ok
    assert minor_figures_only([])[0] is False


# ---------- 接進分類流程

@pytest.fixture
def fenv(env):
    _write(env["tmp"] / "filename_aliases.json", CFG)
    for rel in ("單人/regionA/charK", "cpPairI"):
        (env["granary"] / rel).mkdir(parents=True)
    return env


def test_filename_beats_tagger_on_conflict(fenv):
    _img(fenv, "#Furina 新衣装.png")
    fenv["answers"]["#Furina 新衣装.png"] = ({"cyno_(genshin_impact)": 0.95}, {"1girl": 0.99})
    _run(fenv)
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "#Furina 新衣装.png").exists()
    e = _log(fenv)["#Furina 新衣装.png"]
    assert e["method"] == "filename" and "衝突" in e["filename_note"] and e["image_cast"] == ["charQ"]
    assert e["filename_hits"][0]["matched"] == "#furina"


def test_filename_folder_outside_index_and_skips_ccip(fenv):
    _img(fenv, "#Dahlia.png")
    m = FakeMatcher(general=("charT", 0.01))
    _run(fenv, ccip_matcher=m)
    assert (fenv["granary"] / "單人" / "regionA" / "charK" / "#Dahlia.png").exists()
    assert not any(c[0] == "match" for c in m.calls)


def test_multiple_names_cp_folder_or_review(fenv):
    _img(fenv, "#Kaveh #Cyno.png")
    _img(fenv, "#Kaveh #Furina.png")
    _run(fenv, cp_requires_multi_image=False)
    assert (fenv["granary"] / "cpPairI" / "#Kaveh #Cyno.png").exists()
    assert (fenv["source"] / "待確認" / "#Kaveh #Furina.png").exists()


def test_filename_subset_of_image_keeps_image_cast(fenv):
    # 檔名只寫charC，看圖認出charC＋charQ → 不算衝突，照看圖（進cpPairI要靠 CP；這裡沒有就待確認）
    _img(fenv, "#Kaveh.png")
    fenv["answers"]["#Kaveh.png"] = ({"kaveh_(genshin_impact)": 0.9, "cyno_(genshin_impact)": 0.9}, {"2boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    e = _log(fenv)["#Kaveh.png"]
    assert e["method"] != "filename" and "吻合" in e["filename_note"]


def test_no_filename_rule_switch(fenv):
    _img(fenv, "#Furina 新衣装.png")
    fenv["answers"]["#Furina 新衣装.png"] = ({"cyno_(genshin_impact)": 0.95}, {"1girl": 0.99})
    _run(fenv, filename_rule=False)
    assert (fenv["granary"] / "單人" / "regionC" / "charQ" / "#Furina 新衣装.png").exists()


def test_short_word_does_not_trigger_in_pipeline(fenv):
    _img(fenv, "life is fair.png")
    fenv["answers"]["life is fair.png"] = ({"cyno_(genshin_impact)": 0.95}, {"1boy": 0.99})
    _run(fenv)
    assert (fenv["granary"] / "單人" / "regionC" / "charQ" / "life is fair.png").exists()


def _two(big, small):
    return lambda img: [((0, 0, big, big), 0.9), ((0, 0, small, small), 0.8)]


def test_minor_figure_goes_to_main_solo(fenv):
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    _run(fenv, person_detector=_two(30, 15))  # 225/900 = 0.25
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "duo.png").exists()
    assert _log(fenv)["duo.png"]["minor_figure"]["applied"] is True


def test_big_second_figure_still_review(fenv):
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    _run(fenv, person_detector=_two(30, 20))  # 400/900 = 0.44
    assert (fenv["source"] / "待確認" / "duo.png").exists()
    assert _log(fenv)["duo.png"]["minor_figure"]["applied"] is False


def test_minor_figure_switch_off(fenv):
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    _run(fenv, person_detector=_two(30, 15), minor_figure_rule=False)
    assert (fenv["source"] / "待確認" / "duo.png").exists()


def test_minor_figure_two_recognised_picks_largest_by_ccip(fenv):
    _img(fenv, "kc.png")
    fenv["answers"]["kc.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9}, {"2boys": 0.9})
    m = FakeMatcher(crop_answers=[("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "kc.png").exists()


def test_minor_figure_ccip_blocked_case(fenv):
    _img(fenv, "x.png")
    fenv["answers"]["x.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(general=("charB", 0.05))
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 12), dry_run=True, log_dir=fenv["tmp"] / "out")
    e = _log(fenv, dry=True, out=fenv["tmp"] / "out")["x.png"]
    assert e["route"] == "solo" and e["cast"] == ["charB"] and "charB" in e["destination"]


def test_multi_name_post_image_recognises_one_of_them(fenv):
    # 一篇貼文多張圖：檔名寫 #Kaveh #Cyno（有cpPairI），這張看圖只有charC → 照看圖放charC單人
    _img(fenv, "#Kaveh #Cyno (2).png")
    fenv["answers"]["#Kaveh #Cyno (2).png"] = ({"kaveh_(genshin_impact)": 0.95}, {"1boy": 0.99})
    _run(fenv)
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "#Kaveh #Cyno (2).png").exists()
    assert "其中" in _log(fenv)["#Kaveh #Cyno (2).png"]["filename_note"]


def test_multi_name_unrecognised_uses_ccip_among_named(fenv):
    _img(fenv, "#Kaveh #Furina.png")
    fenv["answers"]["#Kaveh #Furina.png"] = ({}, {"1girl": 0.99})
    m = FakeMatcher(crop_answers=[("charB", 0.03)])
    _run(fenv, ccip_matcher=m)
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "#Kaveh #Furina.png").exists()
    assert any(c[0] == "match_feature" and set(c[1]) == {"charC", "charB"} for c in m.calls)


def test_multi_name_two_people_no_ccip_goes_cp(fenv):
    _img(fenv, "#Kaveh #Cyno duo.png")
    fenv["answers"]["#Kaveh #Cyno duo.png"] = ({}, {"2boys": 0.99})
    m = FakeMatcher(crop_answers=[("charC", 0.01)])
    _run(fenv, ccip_matcher=m)
    assert (fenv["granary"] / "cpPairI" / "#Kaveh #Cyno duo.png").exists()


SHIP_CFG = {"原神": {**CFG["原神"], "ships": {"kavecyno": ["charC", "charQ"], "カヴェcharQJa": ["charC", "charQ"]}}}


def test_ship_name_counts_both_members():
    idx = _index(SHIP_CFG)
    hits = match_filename("#kavecyno らくき.png", idx)
    assert {h.name for h in hits} == {"charC", "charQ"} and all(h.ship for h in hits)
    assert {h.name for h in match_filename("カヴェcharQJa.png", idx)} == {"charC", "charQ"}
    assert match_filename("#kavecynox.png", idx) == []


def test_ship_name_goes_cp_even_if_image_sees_one(fenv):
    _write(fenv["tmp"] / "filename_aliases.json", SHIP_CFG)
    _img(fenv, "#kavecyno.png")
    fenv["answers"]["#kavecyno.png"] = ({"kaveh_(genshin_impact)": 0.95}, {"1boy": 0.99})
    _run(fenv, cp_requires_multi_image=False)
    assert (fenv["granary"] / "cpPairI" / "#kavecyno.png").exists()


def test_multi_name_two_people_image_sees_one_uses_filename_cp(fenv):
    # 檔名 #Kaveh #Cyno、畫面 2 人但看圖只認出charC → 照檔名進cpPairI
    _img(fenv, "#Kaveh #Cyno 2p.png")
    fenv["answers"]["#Kaveh #Cyno 2p.png"] = ({"kaveh_(genshin_impact)": 0.95}, {"2boys": 0.99})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "cpPairI" / "#Kaveh #Cyno 2p.png").exists()



# ---------- 第一層 CP 夾最高級（t162u）＋找搭檔

def _cp(fenv, mapping):
    _write(fenv["index"] / "characters" / "原神" / "cp_map.json", mapping)
    for v in mapping.values():
        (fenv["granary"] / v["relpath"]).mkdir(parents=True, exist_ok=True)


def test_top_cp_beats_person_guard(fenv):
    # 看圖認出charC、charB、charQ，沒有三人夾；第一層有cpPairH → 不待確認，直接進cpPairH
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "cpPairH" / "trio.png").exists()
    assert "第一層 CP 夾最高級" in _log(fenv)["trio.png"]["reason"]


def test_top_cp_switch_off(fenv):
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [], top_cp_rule=False)
    assert (fenv["source"] / "待確認" / "trio.png").exists()


def test_top_cp_ignores_minor_figure_weight_when_partner_found(fenv):
    # 配角規則本來會歸charB單人；小人物框比長相是charC（cpPairH在第一層）→ 進cpPairH
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charB", 0.05), ("charC", 0.4), ("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "cpPairH" / "duo.png").exists()
    e = _log(fenv)["duo.png"]
    assert e["partner_search"]["found"] == ["charC"] and e["minor_figure"]["applied"] is True


def test_partner_not_close_enough_stays_solo(fenv):
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charB", 0.05), ("charC", 0.4), ("charC", 0.2)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "duo.png").exists()


def test_region_pair_rule_used_only_after_top_level(fenv):
    # 雙人規則在 單人/regionC（不是第一層 CP 夾）：找到搭檔才用；第一層沒有符合的
    _cp(fenv, {"cpPairK(regionC)": {"members": ["charC", "charB"], "relpath": "單人/regionC"}})
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charB", 0.05), ("charC", 0.06), ("charC", 0.5)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionC" / "duo.png").exists()
    assert "搭檔" in _log(fenv)["duo.png"]["reason"]


def test_tied_subfolders_go_to_their_top_folder(fenv):
    _cp(fenv, {"甲": {"members": ["charC", "charB"], "relpath": "大組/甲"},
               "乙": {"members": ["charC", "charQ"], "relpath": "大組/乙"}})
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "大組" / "trio.png").exists()


def test_top_cp_keeps_approved_single_person_exception(fenv):
    # 檔名 #Kaveh #Furina、這張畫面只有一個人、看圖只認出charC → 還是charC單人（已核可的例外）
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "#Kaveh #Furina (2).png")
    fenv["answers"]["#Kaveh #Furina (2).png"] = ({"kaveh_(genshin_impact)": 0.95}, {"1boy": 0.99})
    _run(fenv)
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "#Kaveh #Furina (2).png").exists()


def test_filename_conflict_image_cast_not_counted_for_top_cp(fenv):
    # 檔名只寫charB、看圖說charC（衝突，檔名為準）→ 看圖的charC不算出現，仍是charB單人
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "#Furina 二人.png")
    fenv["answers"]["#Furina 二人.png"] = ({"kaveh_(genshin_impact)": 0.95}, {"1girl": 0.99})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "#Furina 二人.png").exists()


def test_filename_single_name_plus_partner_crop_goes_top_cp(fenv):
    # 檔名只寫charB、畫面兩個人、人物框比長相找到charC → cpPairH
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"}})
    _img(fenv, "#Furina 二人.png")
    fenv["answers"]["#Furina 二人.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.3), ("charC", 0.07)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 25))
    assert (fenv["granary"] / "cpPairH" / "#Furina 二人.png").exists()



def test_catch_all_goes_to_its_own_cp_subfolder(fenv):
    # charC總夾（catch_all）底下有 cpPairK 子夾：看圖charC＋charB＋charQ → cpPairK子夾；外面的第一層 cpPairG 不搶
    _write(fenv["index"] / "characters" / "原神" / "catch_all_folders.json", {"charC": "charC總夾"})
    _cp(fenv, {"cpPairK": {"members": ["charC", "charB"], "relpath": "charC總夾/cpPairK"},
               "cpPairG": {"members": ["charB", "charQ"], "relpath": "cpPairG"}})
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "charC總夾" / "cpPairK" / "trio.png").exists()


def test_catch_all_not_moved_to_other_top_folder(fenv):
    _write(fenv["index"] / "characters" / "原神" / "catch_all_folders.json", {"charC": "charC總夾"})
    _cp(fenv, {"cpPairK": {"members": ["charC", "charB"], "relpath": "charC總夾/cpPairK"},
               "cpPairG": {"members": ["charB", "charQ"], "relpath": "cpPairG"}})
    (fenv["granary"] / "charC總夾").mkdir(exist_ok=True)
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"kaveh_(genshin_impact)": 0.9, "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "charC總夾" / "duo.png").exists()



# ---------- 佔比最大的角色規則（t166u，配角規則擴大到所有角色）

def test_dominant_box_is_someone_else(fenv):
    # 看圖只認出charB（小人物），最大的框比長相是charC → charC單人
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.04), ("charB", 0.3)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "duo.png").exists()
    assert "佔比最大" in _log(fenv)["duo.png"]["reason"]


def test_dominant_check_keeps_cast_when_close(fenv):
    # 最大框比長相像charC，但charB也不遠（≤0.25）→ 照舊放charB
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"furina_(genshin_impact)": 0.99}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.04), ("charB", 0.2)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionB" / "charB" / "duo.png").exists()


def test_dominant_rule_for_filename_multi_without_cp(fenv):
    # 檔名 #Kaveh #Furina（沒有 CP 夾）本來待確認；最大框是charC、另一人 < 1/3 → charC單人
    _img(fenv, "#Kaveh #Furina.png")
    fenv["answers"]["#Kaveh #Furina.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "#Kaveh #Furina.png").exists()


def test_dominant_rule_for_unrecognised_image(fenv):
    # 看圖沒認出、整張比長相被人數擋；最大框比所有角色是charC → charC單人
    _img(fenv, "x.png")
    fenv["answers"]["x.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(general=("charT", 0.2), crop_answers=[("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10))
    assert (fenv["granary"] / "單人" / "regionC" / "charC" / "x.png").exists()


def test_dominant_rule_switch_off(fenv):
    _img(fenv, "#Kaveh #Furina.png")
    fenv["answers"]["#Kaveh #Furina.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 10), dominant_rule=False)
    assert (fenv["source"] / "待確認" / "#Kaveh #Furina.png").exists()


def test_dominant_rule_needs_small_others(fenv):
    _img(fenv, "#Kaveh #Furina.png")
    fenv["answers"]["#Kaveh #Furina.png"] = ({}, {"2girls": 0.95})
    m = FakeMatcher(crop_answers=[("charC", 0.05)])
    _run(fenv, ccip_matcher=m, person_detector=_two(30, 20))  # 0.44 不夠小
    assert (fenv["source"] / "待確認" / "#Kaveh #Furina.png").exists()


def test_exact_sub_cp_not_overridden_by_smaller_top(fenv):
    # t180u：三人完全符合「單人/三人組」（非第一層），第一層的雙人cpPairH不能把它蓋掉
    _cp(fenv, {"cpPairH": {"members": ["charC", "charB"], "relpath": "cpPairH"},
               "三人組": {"members": ["charC", "charB", "charQ"], "relpath": "單人/三人組"}})
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "單人" / "三人組" / "trio.png").exists()


def _trio(fenv):
    _img(fenv, "trio.png")
    fenv["answers"]["trio.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9,
                                    "cyno_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})


def test_group_folder_beats_smaller_subfolder(fenv):
    # t183u：三位都是團體夾成員，子夾只有其中兩位 → 放團體夾（像 charAk＋charAl＋charJ → groupTrain，不放cp_pair_j）
    _cp(fenv, {"團體組": {"members": ["charC", "charB", "charQ", "charZ"], "relpath": "團體組"},
               "團體組/cpPairK": {"members": ["charC", "charB"], "relpath": "團體組/cpPairK"}})
    _trio(fenv)
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "團體組" / "trio.png").exists()
    assert "團體夾成員比子夾多" in _log(fenv)["trio.png"]["reason"]


def test_exact_pair_still_goes_to_subfolder(fenv):
    _cp(fenv, {"團體組": {"members": ["charC", "charB", "charQ", "charZ"], "relpath": "團體組"},
               "團體組/cpPairK": {"members": ["charC", "charB"], "relpath": "團體組/cpPairK"}})
    _img(fenv, "duo.png")
    fenv["answers"]["duo.png"] = ({"kaveh_(genshin_impact)": 0.9, "furina_(genshin_impact)": 0.9}, {"multiple_boys": 0.9})
    _run(fenv, person_detector=lambda img: [])
    assert (fenv["granary"] / "團體組" / "cpPairK" / "duo.png").exists()
