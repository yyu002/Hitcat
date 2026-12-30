"""本機分類 CLI 捷徑。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.__main__ import main


if __name__ == "__main__":
    # scripts/run_classify.py 轉去 python -m hitcat
    if len(sys.argv) == 1 or sys.argv[1] != "classify":
        sys.argv.insert(1, "classify")
    main()
