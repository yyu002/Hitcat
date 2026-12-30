"""把 classification_log.json 做成網頁報告：每張圖放到哪、誰分的（tagger / 比長相）。只讀不搬。"""

from __future__ import annotations

import html
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from hitcat.constants import REVIEW_FOLDER
from hitcat.io_util import load_log

REPORT_NAME = "分類報告.html"

METHOD_LABEL = {"tagger": "標籤模型", "ccip": "比長相", "variant": "變體夾規則", "manual": "人工修正", "split": "分割", "filename": "由檔名判斷"}


def file_uri(path: str | Path) -> str:
    """中文、空白、& 都會被 percent-encode，瀏覽器才讀得到。"""
    return Path(path).absolute().as_uri()


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _img(path: str | None, caption: str) -> str:
    if not path:
        return ""
    exists = Path(path).exists()
    inner = (
        f'<img loading="lazy" src="{_esc(file_uri(path))}" alt="{_esc(Path(path).name)}">'
        if exists
        else '<div class="missing">找不到檔案</div>'
    )
    return f"<figure>{inner}<figcaption>{_esc(caption)}</figcaption></figure>"


DUPLICATE_GROUP = "重複（已跳過，原圖沒動）"


def _is_review(entry: dict[str, Any]) -> bool:
    return entry.get("route") == "review" and not entry.get("duplicate_of")


def _is_duplicate(entry: dict[str, Any]) -> bool:
    return bool(entry.get("duplicate_of"))


SPLIT_GROUP = "分割（切出的小圖分到各角色夾，原圖留在原地）"


def _is_split(entry: dict[str, Any]) -> bool:
    return entry.get("route") == "split"


def _new_folders(entries: list[dict[str, Any]]) -> dict[str, list[str]]:
    """會新建（或已新建）的資料夾 → 哪些圖。"""
    out: dict[str, list[str]] = {}
    for e in entries:
        if e.get("new_folder") and not _is_duplicate(e):
            out.setdefault(str(e["new_folder"]), []).append(str(e.get("file_name", "")))
        for c in e.get("split") or []:
            if c.get("accepted") and c.get("folder_exists") is False:
                out.setdefault(str(Path(c["dest"]).parent), []).append(f"{e.get('file_name', '')}（切圖 {c.get('index')}）")
    return out


def _group_labels(entries: list[dict[str, Any]]) -> dict[str, str]:
    """目的資料夾 → 顯示名（去掉共同前綴，比較好讀）。"""
    folders = sorted({str(Path(e["destination"]).parent) for e in entries if not _is_review(e) and not _is_duplicate(e) and not _is_split(e)})
    labels: dict[str, str] = {}
    if folders:
        try:
            common = os.path.commonpath(folders)
        except ValueError:
            common = ""
        base = str(Path(common).parent) if len(folders) == 1 else common
        for folder in folders:
            rel = os.path.relpath(folder, base) if base else folder
            labels[folder] = rel
    return labels


def _people(entry: dict[str, Any]) -> str:
    count = entry.get("person_count")
    used = entry.get("person_tags") or {}
    text = "不知道" if count is None else f"約 {count} 人"
    if used:
        text += "（" + "、".join(f"{t} {float(s):.2f}" for t, s in used.items()) + "）"
    if entry.get("no_humans"):
        text += "；tagger 判定沒有人物"
    return text


def _filename_lines(entry: dict[str, Any]) -> list[str]:
    out = []
    hits = entry.get("filename_hits") or []
    if hits:
        label = "由檔名判斷" if entry.get("filename_decided") else "檔名有角色名"
        text = "、".join(f"「{h.get('matched')}」→{h.get('name')}" for h in hits)
        note = entry.get("filename_note") or ""
        out.append(f'<div class="sub fn">{label}：{_esc(text)}{("（" + _esc(note) + "）") if note else ""}</div>')
    mf = entry.get("minor_figure")
    if isinstance(mf, dict):
        ratios = "、".join(f"{x:.2f}" for x in mf.get("others_vs_main", []))
        state = "已採用" if mf.get("applied") else "未採用"
        out.append(f'<div class="sub fn">配角規則{state}：主角 {_esc(mf.get("main") or "?")}，人物框 {mf.get("boxes")} 個，配角／主角面積 {_esc(ratios or "無")}；{_esc(mf.get("why", ""))}</div>')
    return out


def _short_folder(folder: str | Path) -> str:
    """顯示從糧倉名稱開始的資料夾，例如 示範糧倉\solo\示範地區\示範角色。"""
    path = Path(folder)
    config = Path(__file__).resolve().parent.parent / "configs" / "series_roots.json"
    try:
        roots = json.loads(config.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        roots = {}
    if isinstance(roots, dict):
        for value in roots.values():
            if not isinstance(value, str):
                continue
            base = Path(value)
            try:
                rel = path.relative_to(base)
            except ValueError:
                continue
            return str(Path(base.name) / rel) if str(rel) != "." else base.name
    parts = path.parts
    for i, part in enumerate(parts):
        if part.endswith("糧倉"):
            return str(Path(*parts[i:]))
    return str(path)


def destination_text(entry: dict[str, Any]) -> str:
    dest = str(entry.get("destination", ""))
    if _is_duplicate(entry):
        existing = Path(str(entry["duplicate_of"])).parent
        return f"→ 重複，跳過（已存在於 {_short_folder(existing)}）"
    if _is_split(entry):
        folders = list(dict.fromkeys(_short_folder(Path(c["dest"]).parent) for c in (entry.get("split") or []) if c.get("accepted") and c.get("dest")))
        return "→ 分割：" + ("、".join(folders) if folders else "沒有採用的切圖")
    if _is_review(entry):
        return "→ 留在原地（待確認）"
    if not dest:
        return "→ 沒有目的資料夾"
    return f"→ {_short_folder(Path(dest).parent)}"


def _card(entry: dict[str, Any]) -> str:
    dest = str(entry.get("destination", ""))
    method = str(entry.get("method") or "tagger")
    tags = entry.get("raw_tags") or {}
    tag_text = "、".join(f"{t} {float(s):.2f}" for t, s in tags.items()) if tags else "（沒有角色 tag）"
    cast = entry.get("cast") or []
    ccip = entry.get("ccip") if isinstance(entry.get("ccip"), dict) else None
    lines = [
        f'<div class="dest">{_esc(destination_text(entry))}</div>',
        f'<div class="n">{_esc(entry.get("file_name", Path(dest).name))}</div>',
        f'<div class="sub"><span class="tag {method}">{_esc(METHOD_LABEL.get(method, method))}</span> '
        f'出演：<b>{_esc("、".join(cast) or "（無）")}</b></div>',
        f'<div class="sub reason">原因：{_esc(entry.get("reason", ""))}</div>',
        *_filename_lines(entry),
        f'<div class="sub">人數估計：{_esc(_people(entry))}</div>',
        f'<div class="sub">tagger：{_esc(tag_text)}</div>',
    ]
    if _is_split(entry):
        pics = [_img(entry.get("source_path"), "原圖（留在原地）")]
        crops = entry.get("split") or []
        rows = []
        for c in crops:
            if c.get("accepted"):
                pics.append(_img(c.get("preview") or c.get("dest"), f"{c.get('character')}（{float(c.get('difference') or 0):.3f}）"))
                rows.append(f'<div class="sub ok">切圖 {c.get("index")} → {_esc(c.get("character"))}，差距 {float(c.get("difference") or 0):.3f}：{_esc(c.get("dest"))}</div>')
        skipped = [c for c in crops if not c.get("accepted")]
        if skipped:
            rows.append('<div class="sub">沒採用的人物框：' + "、".join(
                f'{c.get("index")}（{_esc(c.get("character") or "?")} {float(c.get("difference") or 0):.3f}）' for c in skipped) + "（差距 > 0.1）</div>")
        lines += rows
        pics = pics[:4]
    elif entry.get("duplicate_of"):
        pics = [_img(entry.get("source_path"), "原圖（沒動）")]
        lines.append(f'<div class="sub no">糧倉裡相同的檔案：{_esc(Path(str(entry["duplicate_of"])).name)}</div>')
    elif entry.get("dry_run"):
        pics = [_img(entry.get("source_path"), "原圖（還沒搬）")]
        if entry.get("already_exists"):
            lines.append('<div class="sub no">⚠ 目的資料夾已經有同名檔案（可能是重複圖）</div>')
    else:
        pics = [_img(dest, "現在位置")]
    if ccip:
        verdict = '<b class="ok">接受</b>' if ccip.get("accepted") else '<b class="no">未過門檻</b>'
        lines.append(
            f'<div class="sub">比長相：猜 <b>{_esc(ccip.get("guess", ""))}</b>，'
            f'差距 {float(ccip.get("difference", 0)):.3f}（門檻 {_esc(ccip.get("threshold", ""))}）{verdict}</div>'
        )
        if ccip.get("blocked"):
            lines.append(f'<div class="sub no">比長相不採用：{_esc(ccip["blocked"])}</div>')
    if entry.get("variant"):
        v = entry["variant"]
        how = f"檔名有 {v.get('marker')}" if v.get("via") == "filename" else f"比長相 {v.get('variant')} vs 本尊 {v.get('base')}"
        lines.append(f'<div class="sub ok">變體夾規則：{_esc(v.get("name"))}（{_esc(how)}）</div>')
    if entry.get("auto_plan"):
        lines.append(f'<div class="sub">自動判斷原本是：{_esc(entry["auto_plan"].get("route"))} → {_esc(entry["auto_plan"].get("folder"))}</div>')
    if entry.get("alias_tags"):
        lines.append(f'<div class="sub">同一人別名：{_esc("、".join(entry["alias_tags"]))}</div>')
    if entry.get("new_folder"):
        lines.append(f'<div class="sub new">🆕 會新建資料夾：{_esc(entry["new_folder"])}</div>')
    if entry.get("split_attempt"):
        a = entry["split_attempt"]
        lines.append(f'<div class="sub">試過分割但沒採用：{a.get("figures")} 個人物框，對到 {_esc("、".join(a.get("matched") or []) or "無")}</div>')
    lines.append(f'<input class="path" readonly value="{_esc(dest)}" onclick="this.select()">')
    return f'<div class="card"><div class="pics">{"".join(pics)}</div>{"".join(lines)}</div>'


def build_report_html(log_data: dict[str, Any], title: str = "Hitcat 分類報告") -> tuple[str, dict[str, Any]]:
    entries = [e for e in log_data.values() if isinstance(e, dict) and e.get("destination")]
    labels = _group_labels(entries)
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        key = DUPLICATE_GROUP if _is_duplicate(e) else SPLIT_GROUP if _is_split(e) else REVIEW_FOLDER if _is_review(e) else labels.get(str(Path(e["destination"]).parent), str(Path(e["destination"]).parent))
        groups.setdefault(key, []).append(e)
    order = sorted((k for k in groups if k not in (REVIEW_FOLDER, DUPLICATE_GROUP, SPLIT_GROUP)), key=lambda k: (-len(groups[k]), k))
    if SPLIT_GROUP in groups:
        order.insert(0, SPLIT_GROUP)
    if DUPLICATE_GROUP in groups:
        order.append(DUPLICATE_GROUP)
    if REVIEW_FOLDER in groups:
        order.append(REVIEW_FOLDER)

    methods = Counter(str(e.get("method") or "tagger") for e in entries if not _is_review(e) and not _is_duplicate(e))
    new_folders = _new_folders(entries)
    review_count = len(groups.get(REVIEW_FOLDER, []))
    dup_count = len(groups.get(DUPLICATE_GROUP, []))
    stats = {
        "total": len(entries),
        "filed": len(entries) - review_count - dup_count,
        "review": review_count,
        "duplicate": dup_count,
        "per_folder": {k: len(groups[k]) for k in order},
        "methods": dict(methods),
        "split": len(groups.get(SPLIT_GROUP, [])),
        "new_folders": {k: len(v) for k, v in new_folders.items()},
    }

    summary_rows = "".join(
        f'<tr class="{"rv" if k == REVIEW_FOLDER else ""}"><td><a href="#g{i}">{_esc(k)}</a></td><td>{len(groups[k])}</td></tr>'
        for i, k in enumerate(order)
    )
    method_text = "、".join(f"{METHOD_LABEL.get(m, m)} {c} 張" for m, c in sorted(methods.items())) or "無"
    sections = []
    for i, k in enumerate(order):
        review = k == REVIEW_FOLDER
        folder = str(Path(groups[k][0]["destination"]).parent) if k != SPLIT_GROUP else "（各角色夾，見每張卡）"
        head = "⚠ 待確認（留在來源資料夾，沒放進糧倉，請人工看）" if review else f"♻ {k}" if k == DUPLICATE_GROUP else f"✂ {k}" if k == SPLIT_GROUP else f"📁 {k}"
        sections.append(
            f'<section id="g{i}" class="{"rv" if review else ""}"><h3>{_esc(head)}（{len(groups[k])} 張）</h3>'
            f'<div class="sub">資料夾：<input class="path wide" readonly value="{_esc(folder)}" onclick="this.select()"></div>'
            + "".join(_card(e) for e in sorted(groups[k], key=lambda e: str(e.get("file_name", ""))))
            + "</section>"
        )
    new_folder_html = ""
    if new_folders:
        rows = "".join(
            f'<tr><td><input class="path wide" readonly value="{_esc(f)}" onclick="this.select()"></td><td>{len(v)}</td><td class="sub">{_esc("、".join(v[:5]))}</td></tr>'
            for f, v in sorted(new_folders.items())
        )
        new_folder_html = f'<section class="nf"><h3>🆕 會新建的資料夾（{len(new_folders)} 個）</h3><table>{rows}</table></section>'
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>{_esc(title)}</title>
<style>
body{{font-family:"Microsoft JhengHei",sans-serif;margin:16px;background:#faf8f4;color:#222}}
table{{border-collapse:collapse;background:#fff;margin:8px 0}}td{{padding:4px 12px;border-bottom:1px solid #eee}}
tr.rv td{{color:#b35900;font-weight:bold}}a{{color:inherit}}
section{{margin:20px 0;padding:8px;border-radius:10px}}section.rv{{background:#fff3e6;border:2px solid #f0a35e}}
h3{{margin:6px 8px}}
.card{{display:inline-block;vertical-align:top;width:430px;margin:8px;padding:10px;background:#fff;border-radius:10px;box-shadow:0 1px 4px #0002}}
.pics{{display:flex;gap:8px}}figure{{margin:0;flex:1}}
img{{width:100%;height:220px;object-fit:contain;background:#eee;border-radius:6px}}
.missing{{height:220px;display:flex;align-items:center;justify-content:center;background:#fdd;border-radius:6px;color:#900}}
figcaption{{font-size:12px;color:#666}}.n{{font-size:13px;color:#444;margin-top:4px;overflow-wrap:anywhere}}
.dest{{font-size:17px;font-weight:bold;color:#1a5fb4;margin-top:8px;overflow-wrap:anywhere}}
section.rv .dest{{color:#b35900}}.reason{{font-size:11px;color:#666;overflow-wrap:anywhere}}
.sub{{font-size:12px;color:#555;margin-top:2px}}.ok{{color:#1a7f37}}.no{{color:#b35900}}
.new{{color:#0a58ca;font-weight:bold}}section.nf{{background:#e7f1ff;border:2px solid #0a58ca}}
.tag{{display:inline-block;padding:1px 6px;border-radius:4px;font-size:12px;color:#fff;background:#57606a}}.tag.ccip{{background:#8250df}}.tag.filename{{background:#bf8700}}.sub.fn{{color:#9a6700}}
.path{{width:100%;font-size:11px;margin-top:6px;border:1px solid #ddd;border-radius:4px;padding:2px;box-sizing:border-box}}.path.wide{{width:70%}}
</style>
<h2>{_esc(title)}</h2>
<p>共 <b>{stats['total']}</b> 張：歸檔 <b>{stats['filed']}</b> 張（{_esc(method_text)}），待確認 <b class="no">{review_count}</b> 張，重複跳過 {dup_count} 張，分割 {stats['split']} 張。點路徑框會全選，可以直接複製。</p>
{new_folder_html}
<table><tr><td><b>放到哪個資料夾</b></td><td><b>張數</b></td></tr>{summary_rows}</table>
{''.join(sections)}
</html>"""
    return page, stats


def write_report(log_file: Path, out_path: Path | None = None, title: str = "Hitcat 分類報告") -> tuple[Path, dict[str, Any]]:
    log_file = Path(log_file)
    out = Path(out_path) if out_path else log_file.parent / REPORT_NAME
    page, stats = build_report_html(load_log(log_file), title=title)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out, stats
