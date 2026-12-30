"""目的夾已有一模一樣的檔就跳過，不搬、不改名。"""

import json
from pathlib import Path

import hitcat.classify as classify
from hitcat.classify import find_identical_file


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_find_identical_file_by_content(tmp_path):
    folder = tmp_path / "夾"
    folder.mkdir()
    (folder / "other_name.png").write_bytes(b"same")
    (folder / "diff.png").write_bytes(b"diff")
    src = tmp_path / "a.png"
    src.write_bytes(b"same")
    assert find_identical_file(folder, src).name == "other_name.png"
    src.write_bytes(b"xxxx")
    assert find_identical_file(folder, src) is None
    assert find_identical_file(tmp_path / "沒有這夾", src) is None


def test_duplicate_is_skipped_and_source_left(tmp_path, monkeypatch):
    series_dir = tmp_path / "index" / "characters" / "原神"
    _write(series_dir / "tag_map.json", {"tag_to_solo": {"furina_(genshin_impact)": "charB"}})
    _write(series_dir / "solo_folders.json", [{"name": "charB", "relpath": "單人/charB"}])
    _write(series_dir / "cp_map.json", {})
    granary = tmp_path / "糧倉"
    (granary / "單人" / "charB").mkdir(parents=True)
    (granary / "單人" / "charB" / "dup.png").write_bytes(b"same")
    source = tmp_path / "GSH"
    source.mkdir()
    (source / "dup.png").write_bytes(b"same")
    (source / "new.png").write_bytes(b"new!")
    monkeypatch.setattr(
        classify, "predict_tags", lambda p, threshold=0.0, model_name="": ({"furina_(genshin_impact)": 0.9}, {"1girl": 0.99})
    )
    classify.run_pretrained_classification(
        source_dir=source, series_roots={"原神": granary}, index_dir=tmp_path / "index",
        status_callback=lambda _m: None, use_ccip=False, recursive=False,
    )
    assert (source / "dup.png").exists()
    assert not (granary / "單人" / "charB" / "dup_1.png").exists()
    assert (granary / "單人" / "charB" / "new.png").exists()
    log = {v["file_name"]: v for v in json.loads((source / "classification_log.json").read_text(encoding="utf-8")).values()}
    assert log["dup.png"]["skipped"] == "duplicate"
    html = (source / "分類報告.html").read_text(encoding="utf-8")
    assert "重複跳過 1 張" in html
