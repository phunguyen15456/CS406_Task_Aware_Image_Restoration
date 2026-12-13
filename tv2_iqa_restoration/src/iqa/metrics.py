"""Unified Full-Reference IQA evaluator: PSNR, SSIM, LPIPS, DISTS.

Conventions:
- PSNR / SSIM: higher is better (computed on RGB float32 [0, 1], data_range=1.0).
- LPIPS: lower is better (input scaled to [-1, 1], fixed backbone 'alex' or 'vgg').
- DISTS: lower is better (input in [0, 1]).
"""

from typing import Dict, Union

import lpips
import numpy as np
import torch
from DISTS_pytorch import DISTS
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.image_io import numpy_to_tensor


class IQAEvaluator:
    """Computes PSNR, SSIM, LPIPS, and DISTS between reference and target RGB images."""

    def __init__(
        self,
        device: str = "auto",
        lpips_net: str = "alex",
        ssim_win_size: int = 11,
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.lpips_net = lpips_net
        self.ssim_win_size = ssim_win_size

        self.lpips_fn = lpips.LPIPS(net=lpips_net, verbose=False).to(self.device).eval()
        self.dists_fn = DISTS().to(self.device).eval()

        for p in self.lpips_fn.parameters():
            p.requires_grad_(False)
        for p in self.dists_fn.parameters():
            p.requires_grad_(False)

    def _check_pair(self, ref: np.ndarray, target: np.ndarray) -> None:
        if ref.shape != target.shape:
            raise ValueError(f"Shape mismatch: ref {ref.shape} vs target {target.shape}")
        if ref.ndim != 3 or ref.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB images, got {ref.shape}")

    def compute(
        self,
        ref_rgb: np.ndarray,
        target_rgb: np.ndarray,
    ) -> Dict[str, float]:
        """Compute PSNR, SSIM, LPIPS, DISTS for a single (ref, target) RGB float32 [0, 1] pair."""
        self._check_pair(ref_rgb, target_rgb)

        psnr_val = float(peak_signal_noise_ratio(ref_rgb, target_rgb, data_range=1.0))

        min_dim = min(ref_rgb.shape[0], ref_rgb.shape[1])
        win_size = min(self.ssim_win_size, min_dim if min_dim % 2 == 1 else min_dim - 1)
        ssim_val = float(
            structural_similarity(
                ref_rgb,
                target_rgb,
                data_range=1.0,
                channel_axis=2,
                gaussian_weights=True,
                win_size=win_size,
            )
        )

        ref_t = numpy_to_tensor(ref_rgb, device=self.device)
        tgt_t = numpy_to_tensor(target_rgb, device=self.device)

        with torch.no_grad():
            # LPIPS expects [-1, 1]
            lpips_val = float(self.lpips_fn(ref_t * 2.0 - 1.0, tgt_t * 2.0 - 1.0).item())
            # DISTS expects [0, 1]
            dists_val = float(self.dists_fn(ref_t, tgt_t).item())

        return {
            "psnr": psnr_val,
            "ssim": ssim_val,
            "lpips": lpips_val,
            "dists": dists_val,
        }
