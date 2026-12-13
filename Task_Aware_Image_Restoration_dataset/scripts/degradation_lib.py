# degradation_lib.py - thu vien tao image degradation cho de tai Task-Aware Image Restoration
# Moi phien ban degraded duoc sinh TRUC TIEP tu anh clean (khong chong degradation len nhau).
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

CONFIG_VERSION = "2.0"

# severity -> tham so (sigma cho noise/blur, quality cho JPEG)
DEGRADATIONS = {
    "gaussian_noise": {1: 15, 2: 25, 3: 40, 4: 60},
    "gaussian_blur": {1: 1.5, 2: 3.0, 3: 4.5, 4: 6.0},
    "jpeg_compression": {1: 40, 2: 20, 3: 10, 4: 5},
}
EXT = {"gaussian_noise": ".png", "gaussian_blur": ".png", "jpeg_compression": ".jpg"}

PNG_COMPRESS_LEVEL = 3        # PNG lossless, chi anh huong dung luong/toc do
JPEG_SUBSAMPLING = 2          # 4:2:0 co dinh
JPEG_OPTIMIZE = False
JPEG_PROGRESSIVE = False


def seed_for(image_id: str, degradation: str, severity: int, base_seed: int) -> int:
    # Seed xac dinh theo (base_seed, image_id, degradation, severity) -> chay lai cho ket qua giong het.
    key = f"{base_seed}|{image_id}|{degradation}|{severity}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def load_rgb(path) -> np.ndarray:
    # Doc anh thanh RGB uint8 (H, W, 3). KHONG ap dung EXIF transpose de giu nguyen toa do bbox.
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


def gaussian_noise(image: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    # I_noisy = I_clean + N(0, sigma^2), mien 0-255, clip ve [0, 255].
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, float(sigma), size=image.shape).astype(np.float32)
    out = image.astype(np.float32) + noise
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    # Kernel vuong le co dinh: k = 2*ceil(3*sigma)+1 (cover ~3 sigma moi phia). Khong resize/crop.
    k = 2 * int(np.ceil(3.0 * float(sigma))) + 1
    return cv2.GaussianBlur(image, (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT_101)


def _atomic_save(img: Image.Image, out_path, fmt: str, **kwargs) -> None:
    # Ghi ra file .tmp roi doi ten -> khong bao gio de lai file do dang (an toan khi Colab bi ngat).
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    img.save(tmp, format=fmt, **kwargs)
    os.replace(tmp, out_path)


def save_png(image: np.ndarray, out_path) -> None:
    _atomic_save(Image.fromarray(image), out_path, "PNG", compress_level=PNG_COMPRESS_LEVEL)


def jpeg_compression(image: np.ndarray, quality: int, output_path) -> None:
    _atomic_save(Image.fromarray(image), output_path, "JPEG", quality=int(quality),
                 subsampling=JPEG_SUBSAMPLING, optimize=JPEG_OPTIMIZE, progressive=JPEG_PROGRESSIVE)


def variant_id(image_id: str, degradation: str, severity: int) -> str:
    if degradation == "clean":
        return f"{image_id}__clean"
    return f"{image_id}__{degradation}_s{severity}"


def degraded_relpath(degradation: str, severity: int, dataset: str, split: str, image_id: str) -> Path:
    return Path("degraded") / degradation / f"severity_{severity}" / dataset / split / f"{image_id}{EXT[degradation]}"


def is_valid_file(path) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def process_image(image_id: str, dataset: str, split: str, clean_path, out_root,
                  base_seed: int, overwrite: bool = False) -> list:
    # Tao 12 phien ban degraded cua 1 anh clean. Tra ve list log (1 dict / variant).
    out_root = Path(out_root)
    records = []
    image: Optional[np.ndarray] = None
    for deg, levels in DEGRADATIONS.items():
        for sev, param in levels.items():
            rel = degraded_relpath(deg, sev, dataset, split, image_id)
            out = out_root / rel
            seed = seed_for(image_id, deg, sev, base_seed) if deg == "gaussian_noise" else None
            rec = {"variant_id": variant_id(image_id, deg, sev), "image_id": image_id,
                   "degradation": deg, "severity": sev, "parameter_value": param,
                   "seed": seed, "out_path": rel.as_posix(), "status": "", "message": ""}
            try:
                if is_valid_file(out) and not overwrite:
                    rec["status"] = "skipped_exists"
                else:
                    if image is None:
                        image = load_rgb(clean_path)
                    if deg == "gaussian_noise":
                        save_png(gaussian_noise(image, param, seed), out)
                    elif deg == "gaussian_blur":
                        save_png(gaussian_blur(image, param), out)
                    else:
                        jpeg_compression(image, param, out)
                    rec["status"] = "ok"
            except Exception as e:  # noqa: BLE001
                rec["status"] = "error"
                rec["message"] = repr(e)
            records.append(rec)
    return records

