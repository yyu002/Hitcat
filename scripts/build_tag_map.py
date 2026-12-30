"""用現成模型對每個單人夾抽樣，建立 tag → 單人夾名 對照表。不訓練。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.config_load import load_series_roots
from hitcat.constants import DEFAULT_CHARACTER_THRESHOLD, DEFAULT_TAG_MAP_PER_FOLDER, DEFAULT_WD_TAGGER, KNOWN_SERIES
from hitcat.pretrained import calibrate_tag_map_for_series


def main() -> None:
    parser = argparse.ArgumentParser(description="抽樣建立角色 tag 對照表（不訓練）")
    parser.add_argument("--series-roots", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--max-per-folder", type=int, default=DEFAULT_TAG_MAP_PER_FOLDER)
    parser.add_argument("--character-threshold", type=float, default=DEFAULT_CHARACTER_THRESHOLD)
    parser.add_argument("--model", default=DEFAULT_WD_TAGGER)
    parser.add_argument("--series", choices=KNOWN_SERIES, action="append", default=None)
    args = parser.parse_args()

    load_series_roots(args.series_roots)  # 確認路徑存在
    targets = args.series or list(KNOWN_SERIES)
    print("第一次會下載公開 WD Tagger，之後用本機快取。不會用你的圖更新權重。")
    for series_id in targets:
        if not (args.index_dir / "characters" / series_id / "solo_folders.json").exists():
            print(f"略過 {series_id}（沒有 solo_folders.json）")
            continue
        print(f"=== {series_id} ===")
        mapping = calibrate_tag_map_for_series(
            series_id,
            args.index_dir,
            max_per_folder=args.max_per_folder,
            threshold=args.character_threshold,
            model_name=args.model,
        )
        print(f"{series_id}: 對上 {len(mapping)} 個角色 tag → {args.index_dir / 'characters' / series_id / 'tag_map.json'}")


if __name__ == "__main__":
    main()
