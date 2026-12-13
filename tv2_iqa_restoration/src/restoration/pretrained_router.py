"""Baseline 2: pretrained Restormer (noise, blur) + FBCNN (JPEG), routed by known degradation type.

Sources (official, MIT-licensed code vendored in third_party/):
- Restormer (Zamir et al., CVPR 2022) https://github.com/swz30/Restormer
    * gaussian_color_denoising_blind.pth   -> trained on AWGN sigma in [0, 50], LayerNorm 'BiasFree'
    * single_image_defocus_deblurring.pth  -> trained on DPDD (real defocus), LayerNorm 'WithBias'
- FBCNN (Jiang et al., ICCV 2021) https://github.com/jiaxi-jiang/FBCNN
    * fbcnn_color.pth -> blind JPEG artifact removal, quality factor predicted internally

NOTE: routing uses the KNOWN degradation type (oracle routing). NAFNet-FT is blind (one model).
This must be stated when comparing results.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from third_party.network_fbcnn import FBCNN  # noqa: E402
from third_party.restormer_arch import Restormer  # noqa: E402

from src.image_io import pad_to_multiple, unpad  # noqa: E402

ROUTES: Dict[str, Dict] = {
    "gaussian_noise": {
        "arch": "restormer",
        "ckpt": "gaussian_color_denoising_blind.pth",
        "kwargs": {"LayerNorm_type": "BiasFree"},
    },
    "gaussian_blur": {
        "arch": "restormer",
        "ckpt": "single_image_defocus_deblurring.pth",
        "kwargs": {"LayerNorm_type": "WithBias"},
    },
    "jpeg_compression": {
        "arch": "fbcnn",
        "ckpt": "fbcnn_color.pth",
        "kwargs": {},
    },
}


def _load_state_dict(path: Path) -> Dict:
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "params" in sd:
        sd = sd["params"]
    return sd


class PretrainedRouter:
    """Loads one sub-model per degradation lazily and restores (1,3,H,W) tensors in [0,1]."""

    def __init__(
        self,
        weights_dir: Path,
        device: torch.device,
        pad_multiple: int = 8,
        tile_size: int = 256,
        tile_overlap: int = 32,
        use_amp: bool = False,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.pad_multiple = pad_multiple
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.use_amp = use_amp
        self._models: Dict[str, nn.Module] = {}
        self.last_pred_qf: Optional[float] = None

    def checkpoint_id(self, degradation: str) -> str:
        r = ROUTES[degradation]
        return f"{r['arch']}__{Path(r['ckpt']).stem}"

    def _get(self, degradation: str) -> nn.Module:
        if degradation in self._models:
            return self._models[degradation]
        r = ROUTES[degradation]
        if r["arch"] == "restormer":
            model = Restormer(
                inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8],
                num_refinement_blocks=4, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
                bias=False, dual_pixel_task=False, **r["kwargs"],
            )
        else:
            model = FBCNN(in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R")
        model.load_state_dict(_load_state_dict(self.weights_dir / r["ckpt"]), strict=True)
        model = model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        # Keep VRAM low on 6GB GPU: free other sub-models (data is processed grouped by degradation)
        for k in list(self._models.keys()):
            del self._models[k]
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._models[degradation] = model
        return model

    def _forward(self, model: nn.Module, x: torch.Tensor, is_fbcnn: bool) -> torch.Tensor:
        padded, orig_hw = pad_to_multiple(x, multiple=self.pad_multiple)
        with torch.amp.autocast("cuda", enabled=self.use_amp and self.device.type == "cuda"):
            out = model(padded)
        if is_fbcnn:
            out, qf = out
            # FBCNN predicts (1 - QF/100); convert back to standard JPEG QF [0, 100]
            self.last_pred_qf = (1.0 - float(qf.mean().item())) * 100.0
        return unpad(out.float(), orig_hw)

    def _forward_tiled(self, model: nn.Module, x: torch.Tensor, is_fbcnn: bool) -> torch.Tensor:
        _, _, h, w = x.shape
        ts, stride = self.tile_size, self.tile_size - self.tile_overlap
        hs = list(range(0, max(1, h - ts + 1), stride))
        ws = list(range(0, max(1, w - ts + 1), stride))
        if hs[-1] + ts < h:
            hs.append(max(0, h - ts))
        if ws[-1] + ts < w:
            ws.append(max(0, w - ts))
        out = torch.zeros_like(x)
        weight = torch.zeros_like(x)
        qfs = []
        for i in hs:
            for j in ws:
                patch = x[:, :, i:min(i + ts, h), j:min(j + ts, w)]
                pred = self._forward(model, patch, is_fbcnn)
                if is_fbcnn:
                    qfs.append(self.last_pred_qf)
                out[:, :, i:i + pred.shape[2], j:j + pred.shape[3]] += pred
                weight[:, :, i:i + pred.shape[2], j:j + pred.shape[3]] += 1.0
        if is_fbcnn and qfs:
            self.last_pred_qf = float(sum(qfs) / len(qfs))
        return out / weight

    @torch.no_grad()
    def restore(self, x: torch.Tensor, degradation: str) -> Tuple[torch.Tensor, bool]:
        """Returns (restored tensor clamped to [0,1], used_tiling)."""
        model = self._get(degradation)
        is_fbcnn = ROUTES[degradation]["arch"] == "fbcnn"
        self.last_pred_qf = None
        try:
            return self._forward(model, x, is_fbcnn).clamp(0.0, 1.0), False
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self._forward_tiled(model, x, is_fbcnn).clamp(0.0, 1.0), True
