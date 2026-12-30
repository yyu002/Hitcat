"""從糧倉第一層資料夾建立訓練索引。只掃目錄，不搬檔。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允許直接 python scripts/build_dataset.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.config_load import load_series_roots
from hitcat.constants import KNOWN_SERIES
from hitcat.dataset_index import index_series_root, write_character_dataset, write_series_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="建立 Hitcat 訓練集索引")
    parser.add_argument("--series-roots", type=Path, required=True, help="JSON：作品 id → 糧倉路徑")
    parser.add_argument("--output", type=Path, required=True, help="輸出目錄")
    parser.add_argument("--min-images-warn", type=int, default=3)
    parser.add_argument(
        "--folder-rules",
        type=Path,
        default=ROOT / "configs" / "folder_rules.json",
        help="特殊資料夾規則 JSON（沒有這個檔就略過）",
    )
    args = parser.parse_args()

    roots = load_series_roots(args.series_roots)
    all_rules = json.loads(args.folder_rules.read_text(encoding="utf-8")) if args.folder_rules.exists() else {}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    write_series_dataset(output / "series", roots)
    print(f"已寫入作品樣本: {output / 'series'}")

    for series_id in KNOWN_SERIES:
        if series_id not in roots:
            print(f"略過角色索引（沒有路徑）: {series_id}")
            continue
        index = index_series_root(
            series_id,
            roots[series_id],
            min_images_warn=args.min_images_warn,
            folder_rules=all_rules.get(series_id),
        )
        dest = output / "characters" / series_id
        write_character_dataset(dest, index)
        print(
            f"{series_id}: 角色 {len(index.characters)}、CP {len(index.cp_map)}、"
            f"可疑夾 {len(index.suspects)} → {dest}"
        )
        if index.suspects:
            print(f"  請先看 {dest / 'suspect_folders.json'} 再決定要不要把雜夾移出糧倉後重跑。")


if __name__ == "__main__":
    main()
