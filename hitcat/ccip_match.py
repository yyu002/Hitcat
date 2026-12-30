"""比長相：拿使用者自己單人夾的圖當參考，用公開 CCIP 模型在本機比對新圖最像哪個角色。不訓練、不上傳。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hitcat.dataset_index import list_images_deep
from hitcat.io_util import emit_status, load_json

DEFAULT_REFS_PER_CHARACTER = 10
DEFAULT_TOP_K = 3


def ccip_threshold() -> float:
    from imgutils.metrics import ccip_default_threshold

    return float(ccip_default_threshold())


class FeatureCache:
    """圖片路徑 → CCIP 特徵，存成 npz，重跑不用重算。"""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path, allow_pickle=False) as npz:
                keys = list(npz["keys"])
                feats = npz["features"]
                self.data = {str(k): feats[i] for i, k in enumerate(keys)}

    def get_many(self, images: list[Path], status_callback=None, batch: int = 16) -> list[np.ndarray | None]:
        from imgutils.metrics import ccip_batch_extract_features

        missing = [p for p in images if str(p) not in self.data]
        for start in range(0, len(missing), batch):
            chunk = missing[start : start + batch]
            try:
                feats = ccip_batch_extract_features([str(p) for p in chunk])
                for p, f in zip(chunk, feats):
                    self.data[str(p)] = np.asarray(f, dtype=np.float32)
            except Exception:
                for p in chunk:
                    try:
                        self.data[str(p)] = np.asarray(ccip_batch_extract_features([str(p)])[0], dtype=np.float32)
                    except Exception as exc:  # 壞圖略過
                        emit_status(f"  略過 {p.name}: {exc}", status_callback)
            if status_callback and (start // batch) % 10 == 0:
                emit_status(f"  特徵 {min(start + batch, len(missing))}/{len(missing)}", status_callback)
        return [self.data.get(str(p)) for p in images]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.data.keys()))
        feats = np.stack(list(self.data.values())) if self.data else np.zeros((0, 1), dtype=np.float32)
        np.savez(self.path, keys=keys, features=feats)


def solo_reference_pool(index_dir: Path, series_id: str) -> dict[str, list[Path]]:
    """角色 → 單人夾裡所有圖（含子夾）。"""
    series_dir = index_dir / "characters" / series_id
    root = Path(load_json(series_dir / "label_map.json", {}).get("root", ""))
    pool: dict[str, list[Path]] = {}
    for item in load_json(series_dir / "solo_folders.json", []):
        if not isinstance(item, dict) or not item.get("name"):
            continue
        if item.get("no_ccip"):  # t185u：夾裡多半是別的角色（例：char_ai放在pairFolderA），不拿來當參考圖
            continue
        images = list_images_deep(root / str(item.get("relpath") or item["name"]))
        if images:
            pool.setdefault(str(item["name"]), []).extend(images)
    return pool


def split_refs(pool: dict[str, list[Path]], refs: int, holdout: int = 0, seed: int = 0):
    """每個角色固定亂數抽 refs 張當參考、holdout 張當考題（考題不會當參考）。"""
    rng = random.Random(seed)
    ref_map: dict[str, list[Path]] = {}
    test_map: dict[str, list[Path]] = {}
    for name, images in sorted(pool.items()):
        shuffled = sorted(images)
        rng.shuffle(shuffled)
        if holdout and len(shuffled) >= refs + holdout:
            test_map[name] = shuffled[:holdout]
            ref_map[name] = shuffled[holdout : holdout + refs]
        else:
            ref_map[name] = shuffled[:refs]
    return ref_map, test_map


@dataclass
class Match:
    best: str | None
    score: float
    accepted: bool
    ranking: list[tuple[str, float]]
    nearest_ref: str | None


def match_features(
    queries: list[np.ndarray],
    ref_names: list[str],
    ref_feats: list[np.ndarray],
    ref_paths: list[str],
    threshold: float,
    top_k: int = DEFAULT_TOP_K,
) -> list[Match]:
    """一次算完所有查詢 × 參考的差距；每個角色取最像的 k 張平均，分數越低越像。"""
    from imgutils.metrics import ccip_batch_differences

    allf = list(queries) + list(ref_feats)
    diff = ccip_batch_differences(allf)
    q = len(queries)
    names = np.array(ref_names)
    results: list[Match] = []
    for i in range(q):
        row = diff[i, q:]
        per: dict[str, float] = {}
        for name in dict.fromkeys(ref_names):
            vals = np.sort(row[names == name])[:top_k]
            per[name] = float(vals.mean())
        ranking = sorted(per.items(), key=lambda kv: kv[1])
        best, score = ranking[0]
        mask = np.where(names == best)[0]
        nearest = ref_paths[int(mask[np.argmin(row[mask])])]
        results.append(Match(best, score, score <= threshold, ranking[:5], nearest))
    return results


@dataclass
class CcipGuess:
    series: str
    name: str
    score: float
    ranking: list[tuple[str, float]]
    nearest_ref: str | None


class CcipFallback:
    """分類時的比長相備援。模型和參考圖第一次用到才載入，同一次執行只載一次。

    match() 只回報最像誰和差距；收不收由呼叫端用門檻決定。
    """

    def __init__(self, index_dir: Path, refs: int = DEFAULT_REFS_PER_CHARACTER, status_callback=None):
        self.index_dir = Path(index_dir)
        self.refs = refs
        self.status_callback = status_callback
        self._cache: FeatureCache | None = None
        self._series_refs: dict[str, tuple[list[str], list[np.ndarray], list[str]]] = {}

    def _refs_for(self, series_id: str):
        if series_id not in self._series_refs:
            if self._cache is None:
                emit_status("  載入比長相（CCIP）參考特徵…", self.status_callback)
                self._cache = FeatureCache(self.index_dir / "ccip_cache.npz")
            ref_map, _ = split_refs(solo_reference_pool(self.index_dir, series_id), self.refs)
            names, feats, paths = [], [], []
            before = len(self._cache.data)
            for name, images in ref_map.items():
                for p, f in zip(images, self._cache.get_many(images, self.status_callback)):
                    if f is not None:
                        names.append(name)
                        feats.append(f)
                        paths.append(str(p))
            if len(self._cache.data) != before:
                self._cache.save()
            self._series_refs[series_id] = (names, feats, paths)
            emit_status(f"  {series_id}: {len(set(names))} 個角色、{len(names)} 張參考", self.status_callback)
        return self._series_refs[series_id]

    def match(self, image: Path, series_ids: list[str]) -> CcipGuess | None:
        from imgutils.metrics import ccip_batch_extract_features

        # 新圖特徵不寫進快取（檔案之後會被搬走）
        query = np.asarray(ccip_batch_extract_features([str(image)])[0], dtype=np.float32)
        best: CcipGuess | None = None
        for series_id in series_ids:
            names, feats, paths = self._refs_for(series_id)
            if not names:
                continue
            m = match_features([query], names, feats, paths, threshold=0.0)[0]
            if best is None or m.score < best.score:
                best = CcipGuess(series_id, str(m.best), float(m.score), m.ranking, m.nearest_ref)
        return best

    # ---- 第二批新增：分割、variantA規則用 ----

    def features(self, image) -> np.ndarray:
        """image 可以是路徑或 PIL 圖（切出來的人）。新圖特徵不寫進快取。"""
        from imgutils.metrics import ccip_batch_extract_features

        src = str(image) if isinstance(image, (str, Path)) else image
        return np.asarray(ccip_batch_extract_features([src])[0], dtype=np.float32)

    def _folder_refs(self, key: str, folder: Path) -> tuple[list[np.ndarray], list[str]]:
        """任意資料夾（例如 variantA）固定亂數抽 refs 張當參考。"""
        cache_key = f"folder::{key}"
        if cache_key not in self._series_refs:
            if self._cache is None:
                self._cache = FeatureCache(self.index_dir / "ccip_cache.npz")
            ref_map, _ = split_refs({key: list_images_deep(Path(folder))}, self.refs)
            images = ref_map.get(key, [])
            before = len(self._cache.data)
            pairs = [(p, f) for p, f in zip(images, self._cache.get_many(images, self.status_callback)) if f is not None]
            if len(self._cache.data) != before:
                self._cache.save()
            self._series_refs[cache_key] = ([key] * len(pairs), [f for _, f in pairs], [str(p) for p, _ in pairs])
        _names, feats, paths = self._series_refs[cache_key]
        return feats, paths

    def score_folder(self, query: np.ndarray, key: str, folder: Path) -> float | None:
        """query 跟某資料夾參考圖的差距（最像的 k 張平均）；沒有參考圖回 None。"""
        feats, paths = self._folder_refs(key, folder)
        if not feats:
            return None
        return float(match_features([query], [key] * len(feats), feats, paths, threshold=0.0)[0].score)

    def match_feature(self, query: np.ndarray, series_ids: list[str], names: list[str] | None = None) -> CcipGuess | None:
        """跟 match() 一樣，但吃現成特徵；names 有給就只在這幾位角色裡比（分割用）。"""
        best: CcipGuess | None = None
        allowed = set(names) if names else None
        for series_id in series_ids:
            ref_names, feats, paths = self._refs_for(series_id)
            if allowed is not None:
                keep = [i for i, n in enumerate(ref_names) if n in allowed]
                ref_names = [ref_names[i] for i in keep]
                feats = [feats[i] for i in keep]
                paths = [paths[i] for i in keep]
            if not ref_names:
                continue
            m = match_features([query], ref_names, feats, paths, threshold=0.0)[0]
            if best is None or m.score < best.score:
                best = CcipGuess(series_id, str(m.best), float(m.score), m.ranking, m.nearest_ref)
        return best
