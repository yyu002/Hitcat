"""第二關：對一個資料夾的圖「只猜不搬」，產生網頁報告讓使用者用眼睛驗收。"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hitcat.ccip_match import DEFAULT_REFS_PER_CHARACTER, FeatureCache, match_features, solo_reference_pool, split_refs
from hitcat.constants import DEFAULT_CCIP_ACCEPT, IMAGE_EXTENSIONS


def uri(path: str | Path) -> str:
    return Path(path).resolve().as_uri()


def main() -> None:
    parser = argparse.ArgumentParser(description="比長相預覽（不搬檔）")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="輸出 html")
    parser.add_argument("--index-dir", type=Path, default=ROOT / "datasets")
    parser.add_argument("--series", default="原神")
    parser.add_argument("--refs", type=int, default=DEFAULT_REFS_PER_CHARACTER)
    parser.add_argument("--threshold", type=float, default=DEFAULT_CCIP_ACCEPT)
    args = parser.parse_args()

    pool = solo_reference_pool(args.index_dir, args.series)
    ref_map, _ = split_refs(pool, args.refs)
    cache = FeatureCache(args.index_dir / "ccip_cache.npz")
    ref_names, ref_paths, ref_feats = [], [], []
    for name, paths in ref_map.items():
        for p, f in zip(paths, cache.get_many(paths, print)):
            if f is not None:
                ref_names.append(name)
                ref_paths.append(str(p))
                ref_feats.append(f)
    images = sorted(p for p in args.source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    feats = cache.get_many(images, print)
    cache.save()
    pairs = [(p, f) for p, f in zip(images, feats) if f is not None]
    matches = match_features([f for _, f in pairs], ref_names, ref_feats, ref_paths, args.threshold)

    passed = sum(m.accepted for m in matches)
    rows = []
    for i, ((p, _), m) in enumerate(zip(pairs, matches), 1):
        others = "、".join(f"{html.escape(n)} {s:.3f}" for n, s in m.ranking[1:4])
        badge = '<b class="ok">會歸檔</b>' if m.accepted else '<b class="no">留待確認</b>'
        rows.append(
            f'<div class="card"><div class="n">#{i} {html.escape(p.name)}</div>'
            f'<div class="pics"><figure><img src="{uri(p)}"><figcaption>新圖</figcaption></figure>'
            f'<figure><img src="{uri(m.nearest_ref)}"><figcaption>參考：{html.escape(m.best or "")}</figcaption></figure></div>'
            f'<div>{badge} 猜：<b>{html.escape(m.best or "")}</b>（差距 {m.score:.3f}）</div>'
            f'<div class="sub">其次：{others}</div></div>'
        )
    page = f"""<!doctype html><meta charset="utf-8"><title>Hitcat 比長相預覽</title>
<style>body{{font-family:sans-serif;margin:16px;background:#faf8f4}}.card{{display:inline-block;vertical-align:top;width:430px;margin:8px;padding:10px;background:#fff;border-radius:10px;box-shadow:0 1px 4px #0002}}
.pics{{display:flex;gap:8px}}figure{{margin:0;flex:1}}img{{width:100%;height:220px;object-fit:contain;background:#eee;border-radius:6px}}figcaption{{font-size:12px;color:#666}}
.ok{{color:#1a7f37}}.no{{color:#b35900}}.sub{{font-size:12px;color:#666}}.n{{font-size:12px;color:#999}}</style>
<h2>Hitcat 比長相預覽（只猜不搬）</h2>
<p>來源：{html.escape(str(args.source))}｜門檻 {args.threshold}｜共 {len(pairs)} 張，會歸檔 {passed} 張。差距越小越像。請看「新圖」和「參考」是不是同一個角色。</p>
{''.join(rows)}"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    print(f"共 {len(pairs)} 張，會歸檔 {passed} 張 → {args.out}")
    for (p, _), m in zip(pairs, matches):
        print(f"  {p.name[-13:]} {m.best} {m.score:.3f} {'歸檔' if m.accepted else '待確認'}")


if __name__ == "__main__":
    main()
