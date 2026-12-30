"""用既有的 classification_log.json 補做分類報告網頁（只讀不搬）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.report import REPORT_NAME, write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="從分類日誌產生 HTML 報告")
    parser.add_argument("--log", type=Path, required=True, help="classification_log.json")
    parser.add_argument("--out", type=Path, default=None, help=f"預設：日誌旁邊的 {REPORT_NAME}")
    args = parser.parse_args()
    if not args.log.exists():
        raise SystemExit(f"找不到日誌: {args.log}")
    out, stats = write_report(args.log, args.out)
    print(f"報告：{out}")
    print(f"共 {stats['total']} 張，歸檔 {stats['filed']}，待確認 {stats['review']}，方式 {stats['methods']}")


if __name__ == "__main__":
    main()
