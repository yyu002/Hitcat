"""python -m hitcat classify | pretrained"""

from __future__ import annotations

import argparse
from pathlib import Path

from hitcat.batch_rules import parse_ccip_series
from hitcat.classify import run_classification, run_pretrained_classification
from hitcat.config_load import load_series_roots
from hitcat.constants import (
    DEFAULT_CCIP_ACCEPT,
    DEFAULT_CCIP_REFS,
    DEFAULT_CHARACTER_THRESHOLD,
    DEFAULT_GAME_CONFIDENCE_MIN,
    DEFAULT_WD_TAGGER,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hitcat ver2 本機分類")
    sub = parser.add_subparsers(dest="command", required=True)

    classify = sub.add_parser("classify", help="（舊）自訓 ONNX：作品模型 + 角色模型")
    classify.add_argument("--source", required=True, type=Path)
    classify.add_argument("--dest", required=True, type=Path)
    classify.add_argument("--models", required=True, type=Path)
    classify.add_argument("--game-confidence-min", type=float, default=DEFAULT_GAME_CONFIDENCE_MIN)
    classify.add_argument("--character-threshold", type=float, default=DEFAULT_CHARACTER_THRESHOLD)
    classify.add_argument("--no-path-rules", action="store_true")

    pretrained = sub.add_parser("pretrained", help="現成角色模型：認人後搬進糧倉（不訓練）")
    pretrained.add_argument("--source", required=True, type=Path, help="還沒分的圖")
    pretrained.add_argument("--series-roots", required=True, type=Path, help="各作糧倉路徑 JSON")
    pretrained.add_argument("--index-dir", type=Path, default=Path("datasets"))
    pretrained.add_argument("--character-threshold", type=float, default=DEFAULT_CHARACTER_THRESHOLD)
    pretrained.add_argument("--model", default=DEFAULT_WD_TAGGER)
    pretrained.add_argument("--no-path-rules", action="store_true")
    pretrained.add_argument("--no-ccip", action="store_true", help="關掉比長相備援（只用 tagger）")
    pretrained.add_argument("--ccip-threshold", type=float, default=DEFAULT_CCIP_ACCEPT, help="比長相差距門檻，越小越嚴")
    pretrained.add_argument("--ccip-refs", type=int, default=DEFAULT_CCIP_REFS, help="每個角色抽幾張參考圖")
    pretrained.add_argument("--top-level-only", action="store_true", help="只分來源最上層的散圖，不進子資料夾")
    pretrained.add_argument("--dry-run", action="store_true", help="預演：只算會放到哪、出報告，不搬檔")
    pretrained.add_argument("--log-dir", type=Path, default=None, help="日誌和報告放哪（預設：來源資料夾）")
    pretrained.add_argument(
        "--ccip-series", default="all",
        help="比長相只比哪些作品：原神 / 星鐵 / 絕區零 / all（可用逗號列多個，預設 all）",
    )
    pretrained.add_argument(
        "--rules", type=Path, default=Path("configs") / "routing_rules.json",
        help="別名、缺夾自動建、variantA等規則（檔案不存在就不用）",
    )
    pretrained.add_argument("--corrections", type=Path, default=None, help="人工修正清單 JSON（照清單蓋過自動判斷）")
    pretrained.add_argument("--no-auto-split", action="store_true", help="關掉多人設定圖的自動分割（清單指定的仍會切）")
    pretrained.add_argument("--no-filename-rule", action="store_true", help="關掉檔名認角色（預設開；衝突時以檔名為準）")
    pretrained.add_argument("--no-minor-figure-rule", action="store_true", help="關掉配角規則（配角面積 < 主角 1/3 歸主角單人夾）")
    pretrained.add_argument("--no-dominant-rule", action="store_true", help="配角規則只用舊版（不擴大到所有角色：檔名多人、看圖沒認出、主角框確認）")
    pretrained.add_argument("--no-top-cp-rule", action="store_true", help="關掉「第一層 CP 夾最高級」與找搭檔")
    pretrained.add_argument("--filename-aliases", type=Path, default=None, help="檔名別名 JSON（預設：rules 旁的 filename_aliases.json）")

    args = parser.parse_args()
    if args.command == "classify":
        run_classification(
            source_dir=args.source,
            dest_dir=args.dest,
            models_dir=args.models,
            game_confidence_min=args.game_confidence_min,
            character_threshold=args.character_threshold,
            use_path_rules=not args.no_path_rules,
        )
    elif args.command == "pretrained":
        run_pretrained_classification(
            source_dir=args.source,
            series_roots=load_series_roots(args.series_roots),
            index_dir=args.index_dir,
            character_threshold=args.character_threshold,
            use_path_rules=not args.no_path_rules,
            model_name=args.model,
            use_ccip=not args.no_ccip,
            ccip_threshold=args.ccip_threshold,
            ccip_refs=args.ccip_refs,
            recursive=not args.top_level_only,
            dry_run=args.dry_run,
            log_dir=args.log_dir,
            ccip_series=parse_ccip_series(args.ccip_series),
            rules_path=args.rules if args.rules and args.rules.exists() else None,
            corrections_path=args.corrections,
            auto_split=not args.no_auto_split,
            filename_rule=not args.no_filename_rule,
            minor_figure_rule=not args.no_minor_figure_rule,
            top_cp_rule=not args.no_top_cp_rule,
            dominant_rule=not args.no_dominant_rule,
            filename_aliases_path=args.filename_aliases,
        )


if __name__ == "__main__":
    main()
