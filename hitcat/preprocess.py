"""推論用的圖像正規化，須與 export_onnx 寫出的 preprocess.json 一致。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from hitcat.constants import DEFAULT_IMAGE_SIZE
from hitcat.io_util import load_json


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_preprocess(path: Path) -> dict:
    data = load_json(path, {})
    return {
        "image_size": int(data.get("image_size", DEFAULT_IMAGE_SIZE)),
        "mean": tuple(data.get("mean", IMAGENET_MEAN)),
        "std": tuple(data.get("std", IMAGENET_STD)),
    }


def image_to_nchw(image_path: Path, image_size: int, mean: tuple, std: tuple) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((image_size, image_size), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32) / 255.0
    array = (array - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]
