"""分類報告：用假日誌，不需要模型。"""

import html
import json
import re
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from hitcat.report import build_report_html, file_uri, write_report


def _fake(tmp_path: Path):
    solo = tmp_path / "糧倉 A" / "solo" / "示範角色C"
    review = tmp_path / "輸入" / "待確認"
    ref = tmp_path / "糧倉 A" / "參考圖.png"
    for d in (solo, review):
        d.mkdir(parents=True)
    (solo / "a 1.png").write_bytes(b"x")
    (solo / "b.png").write_bytes(b"x")
    (review / "c.png").write_bytes(b"x")
    ref.write_bytes(b"x")
    log = {
        "k1": {"file_name": "a 1.png", "destination": str(solo / "a 1.png"), "route": "solo", "method": "ccip",
               "cast": ["示範角色C"], "raw_tags": {},
               "ccip": {"guess": "示範角色C", "difference": 0.03, "threshold": 0.08, "accepted": True, "nearest_ref": str(ref)}},
        "k2": {"file_name": "b.png", "destination": str(solo / "b.png"), "route": "solo", "method": "tagger",
               "cast": ["示範角色C"], "raw_tags": {"x_(genshin_impact)": 0.9}},
        "k3": {"file_name": "c.png", "destination": str(review / "c.png"), "route": "review", "method": "tagger",
               "cast": [], "raw_tags": {},
               "ccip": {"guess": "示範角色D", "difference": 0.15, "threshold": 0.08, "accepted": False}},
    }
    return log, ref


def _srcs(page: str) -> list[Path]:
    return [Path(url2pathname(urlparse(u).path)) for u in re.findall(r'src="([^"]+)"', page.replace("&amp;", "&"))]


def test_report_summary_and_groups(tmp_path):
    log, ref = _fake(tmp_path)
    page, stats = build_report_html(log)
    assert stats["total"] == 3 and stats["filed"] == 2 and stats["review"] == 1
    assert stats["methods"] == {"ccip": 1, "tagger": 1}
    assert list(stats["per_folder"])[-1] == "待確認"
    assert 'loading="lazy"' in page
    assert "http" not in page  # 不用外部資源


def test_report_images_point_to_real_files(tmp_path):
    log, ref = _fake(tmp_path)
    page, _ = build_report_html(log)
    srcs = _srcs(page)
    assert len(srcs) == 3  # 只顯示三張原圖或已搬移的圖
    assert all(p.exists() for p in srcs)
    assert file_uri(ref) not in page.replace("&amp;", "&")
    assert "參考：" not in page


def test_write_report_next_to_log(tmp_path):
    log, _ = _fake(tmp_path)
    log_file = tmp_path / "輸入" / "classification_log.json"
    log_file.write_text(json.dumps(log, ensure_ascii=False), encoding="utf-8")
    out, stats = write_report(log_file)
    assert out == log_file.parent / "分類報告.html"
    assert out.exists() and stats["total"] == 3


def test_report_cards_show_destination_without_reference(tmp_path):
    log, ref = _fake(tmp_path)
    base = Path("D:/hitcat-demo/collections/星鐵示範糧倉")
    single = base / "solo" / "示範地區A" / "示範角色A" / "a.png"
    other = base / "solo" / "示範地區B" / "示範角色B" / "b.png"
    source = str(tmp_path / "糧倉 A" / "solo" / "示範角色C" / "a 1.png")
    ccip = {"guess": "示範角色C", "difference": 0.03, "threshold": 0.08, "accepted": True, "nearest_ref": str(ref)}
    common = {"source_path": source, "dry_run": True, "ccip": ccip, "reason": "測試原因"}
    log = {
        "one": {**common, "file_name": "one.png", "route": "solo", "destination": str(single)},
        "review": {**common, "file_name": "review.png", "route": "review", "destination": str(tmp_path / "待確認" / "r.png")},
        "dup": {**common, "file_name": "dup.png", "route": "solo", "destination": str(other), "duplicate_of": str(single)},
        "split": {**common, "file_name": "split.png", "route": "split", "destination": source,
                  "split": [{"index": 0, "accepted": True, "character": "示範角色A", "dest": str(single), "preview": source},
                            {"index": 1, "accepted": True, "character": "示範角色B", "dest": str(other), "preview": source}]},
    }
    page, stats = build_report_html(log)
    assert stats["total"] == 4
    folder = str(Path("星鐵示範糧倉") / "solo" / "示範地區A" / "示範角色A")
    folder2 = str(Path("星鐵示範糧倉") / "solo" / "示範地區B" / "示範角色B")
    for expected in [
        f"→ {folder}",
        "→ 留在原地（待確認）",
        f"→ 重複，跳過（已存在於 {folder}）",
        f"→ 分割：{folder}、{folder2}",
    ]:
        assert f'<div class="dest">{html.escape(expected)}</div>' in page
    assert page.count('<div class="dest">') == 4
    assert "參考：" not in page
    assert file_uri(ref) not in page.replace("&amp;", "&")
    assert Path(str(single)) not in _srcs(page)
    assert all(p == Path(source) for p in _srcs(page))
    for name in ("one.png", "review.png", "dup.png", "split.png"):
        assert name in page
    assert "原因：測試原因" in page
