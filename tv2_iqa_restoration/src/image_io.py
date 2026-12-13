"""Shared image I/O and preprocessing utilities for TV2 (and TV3/TV4).

Follows TV1's dataset conventions:
- RGB color space (grayscale images are converted to 3-channel RGB).
- NO EXIF transpose (to preserve exact pixel alignment with VOC2007 XML bboxes).
- Pixel range [0.0, 1.0] in float32, no resizing or cropping.
"""

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_rgb_uint8(path: Union[str, Path]) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3) without EXIF transpose."""
    with Image.open(path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)


def load_rgb_float(path: Union[str, Path]) -> np.ndarray:
    """Load an image as RGB float32 (H, W, 3) in [0.0, 1.0]."""
    arr = load_rgb_uint8(path)
    return arr.astype(np.float32) / 255.0


def save_rgb_uint8(arr: np.ndarray, path: Union[str, Path]) -> None:
    """Save an RGB image (uint8 or float32 in [0, 1]) as lossless PNG or JPEG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def numpy_to_tensor(arr: np.ndarray, device: Union[str, torch.device] = "cpu") -> torch.Tensor:
    """Convert (H, W, 3) float32 [0, 1] numpy array to (1, 3, H, W) tensor."""
    tensor = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert (1, 3, H, W) or (3, H, W) tensor in [0, 1] to (H, W, 3) float32 numpy."""
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    arr = tensor.detach().cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 0)
    return arr.astype(np.float32)


def pad_to_multiple(tensor: torch.Tensor, multiple: int = 8) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Reflect-pad (B, C, H, W) tensor so H and W are divisible by `multiple`."""
    _, _, h, w = tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    return padded, (h, w)


def unpad(tensor: torch.Tensor, orig_hw: Tuple[int, int]) -> torch.Tensor:
    """Crop (B, C, H', W') tensor back to original (H, W)."""
    h, w = orig_hw
    return tensor[:, :, :h, :w]
