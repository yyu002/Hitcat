"""本機 ONNX 推理：作品 softmax + 角色多標籤。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hitcat.constants import (
    DEFAULT_CHARACTER_THRESHOLD,
    DEFAULT_GAME_CONFIDENCE_MIN,
    KNOWN_SERIES,
)
from hitcat.io_util import load_json
from hitcat.preprocess import image_to_nchw, load_preprocess


def create_onnx_session(model_path: Path):
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers: list[str] = []
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(model_path), providers=providers)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


class OnnxClassifier:
    def __init__(self, model_path: Path, preprocess_path: Path | None = None):
        self.session = create_onnx_session(model_path)
        preprocess_file = preprocess_path or model_path.with_name("preprocess.json")
        self.preprocess = load_preprocess(preprocess_file)
        inputs = self.session.get_inputs()
        self.input_name = inputs[0].name

    def logits(self, image_path: Path) -> np.ndarray:
        batch = image_to_nchw(
            image_path,
            self.preprocess["image_size"],
            self.preprocess["mean"],
            self.preprocess["std"],
        )
        outputs = self.session.run(None, {self.input_name: batch})
        return np.asarray(outputs[0])[0]


def load_id_to_label(label_map_path: Path) -> dict[int, str]:
    data = load_json(label_map_path, {})
    raw = data.get("id_to_label") or {}
    if raw:
        return {int(k): str(v) for k, v in raw.items()}
    label_to_id = data.get("label_to_id") or {}
    return {int(v): str(k) for k, v in label_to_id.items()}


def predict_series(
    classifier: OnnxClassifier,
    image_path: Path,
    id_to_label: dict[int, str],
    min_confidence: float = DEFAULT_GAME_CONFIDENCE_MIN,
) -> tuple[str, float]:
    probs = _softmax(classifier.logits(image_path))
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    label = id_to_label.get(idx, "other")
    if confidence < min_confidence:
        return "other", confidence
    return label, confidence


def predict_cast(
    classifier: OnnxClassifier,
    image_path: Path,
    id_to_label: dict[int, str],
    threshold: float = DEFAULT_CHARACTER_THRESHOLD,
) -> tuple[list[str], dict[str, float]]:
    scores = _sigmoid(classifier.logits(image_path))
    scored = {id_to_label[i]: float(scores[i]) for i in range(len(scores)) if i in id_to_label}
    cast = [name for name, score in scored.items() if score >= threshold]
    cast.sort(key=lambda name: scored[name], reverse=True)
    return cast, scored


def is_known_series(series_id: str) -> bool:
    return series_id in KNOWN_SERIES
