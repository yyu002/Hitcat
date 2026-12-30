"""只看最上層、預演不搬檔。假 tagger，不下載模型。"""

import json
from pathlib import Path

import hitcat.classify as classify
from hitcat.classify import find_candidate_files


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _setup(tmp_path, monkeypatch):
    series_dir = tmp_path / "index" / "characters" / "原神"
    _write(series_dir / "tag_map.json", {"tag_to_solo": {"furina_(genshin_impact)": "charB"}})
    _write(series_dir / "solo_folders.json", [{"name": "charB", "relpath": "單人/charB"}])
    _write(series_dir / "cp_map.json", {})
    source = tmp_path / "GSH"
    (source / "單人").mkdir(parents=True)
    (source / "top.png").write_bytes(b"x")
    (source / "單人" / "nested.png").write_bytes(b"x")
    monkeypatch.setattr(
        classify, "predict_tags", lambda p, threshold=0.0, model_name="": ({"furina_(genshin_impact)": 0.9}, {"1girl": 0.99})
    )
    return source, tmp_path / "index", tmp_path / "糧倉"


def test_top_level_only_skips_subfolders(tmp_path, monkeypatch):
    source, _, _ = _setup(tmp_path, monkeypatch)
    assert [p.name for p in find_candidate_files(source, source, recursive=False)] == ["top.png"]
    assert len(find_candidate_files(source, source)) == 2


def test_dry_run_moves_nothing_and_writes_preview(tmp_path, monkeypatch):
    source, index, granary = _setup(tmp_path, monkeypatch)
    out = tmp_path / "預覽"
    classify.run_pretrained_classification(
        source_dir=source, series_roots={"原神": granary}, index_dir=index, status_callback=lambda _m: None,
        use_ccip=False, recursive=False, dry_run=True, log_dir=out,
    )
    assert (source / "top.png").exists() and (source / "單人" / "nested.png").exists()
    assert not granary.exists() or not any(granary.rglob("*.png"))
    log = json.loads((out / "classification_dryrun_log.json").read_text(encoding="utf-8"))
    (entry,) = log.values()
    assert entry["dry_run"] and entry["destination"].endswith(str(Path("單人") / "charB" / "top.png"))
    assert (out / "分類預覽.html").exists()
    assert not (source / "classification_log.json").exists()
