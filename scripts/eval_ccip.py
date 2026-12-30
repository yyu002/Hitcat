"""第一關：從單人夾抽考題（不當參考），看比長相猜對幾張。不搬檔。"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.ccip_match import (
    DEFAULT_REFS_PER_CHARACTER,
    FeatureCache,
    ccip_threshold,
    match_features,
    solo_reference_pool,
    split_refs,
)
from hitcat.io_util import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="比長相離線考試（不搬檔）")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--series", default="原神")
    parser.add_argument("--refs", type=int, default=DEFAULT_REFS_PER_CHARACTER)
    parser.add_argument("--holdout", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    threshold = args.threshold if args.threshold is not None else ccip_threshold()
    pool = solo_reference_pool(args.index_dir, args.series)
    ref_map, test_map = split_refs(pool, args.refs, args.holdout)
    cache = FeatureCache(args.index_dir / "ccip_cache.npz")

    ref_names, ref_paths, ref_feats = [], [], []
    for name, paths in ref_map.items():
        for p, f in zip(paths, cache.get_many(paths, print)):
            if f is not None:
                ref_names.append(name)
                ref_paths.append(str(p))
                ref_feats.append(f)
    tests = [(name, p) for name, paths in test_map.items() for p in paths]
    test_feats = cache.get_many([p for _, p in tests], print)
    cache.save()
    pairs = [(t, f) for t, f in zip(tests, test_feats) if f is not None]
    matches = match_features([f for _, f in pairs], ref_names, ref_feats, ref_paths, threshold)

    total = len(pairs)
    top1 = sum(1 for (t, _), m in zip(pairs, matches) if m.best == t[0])
    accepted = [(t, m) for (t, _), m in zip(pairs, matches) if m.accepted]
    acc_right = sum(1 for t, m in accepted if m.best == t[0])
    confusions = Counter((t[0], m.best) for t, m in accepted if m.best != t[0])

    print(f"門檻 {threshold:.3f}｜角色 {len(ref_map)}（有考題 {len(test_map)}）｜考題 {total} 張")
    print(f"只看第一名：猜對 {top1}/{total}（{top1 / max(total, 1):.0%}）")
    print(
        f"過門檻才歸檔：歸檔 {len(accepted)}/{total}（{len(accepted) / max(total, 1):.0%}），"
        f"其中對 {acc_right}/{len(accepted)}（{acc_right / max(len(accepted), 1):.0%}），其餘進待確認"
    )
    for (truth, guess), n in confusions.most_common(15):
        print(f"  誤認：{truth} → {guess} ×{n}")
    save_json(
        args.index_dir / "characters" / args.series / "ccip_eval.json",
        {
            "threshold": threshold,
            "tests": [
                {"truth": t[0], "path": str(t[1]), "guess": m.best, "score": m.score, "accepted": m.accepted}
                for (t, _), m in zip(pairs, matches)
            ],
        },
    )


if __name__ == "__main__":
    main()
