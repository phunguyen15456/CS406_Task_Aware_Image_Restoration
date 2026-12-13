"""Paired clean/degraded dataset for training and validating restoration baselines."""

import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.image_io import load_rgb_float


class PairedRestorationDataset(Dataset):
    """Loads (degraded, clean) RGB float32 [0, 1] pairs from TV2_clean_degraded_pairs.csv."""

    def __init__(
        self,
        pairs_csv: Path,
        processed_root: Path,
        split: str = "train",
        patch_size: Optional[int] = 128,
        augment: bool = True,
        max_samples: Optional[int] = None,
        seed: int = 2024,
    ) -> None:
        self.processed_root = Path(processed_root)
        self.patch_size = patch_size
        self.augment = augment

        df = pd.read_csv(pairs_csv, dtype=str)
        df = df[df["split"] == split].reset_index(drop=True)

        if max_samples is not None and max_samples < len(df):
            # Stratified-like uniform subsample so all degradations/severities are represented
            step = max(1, len(df) // max_samples)
            df = df.iloc[::step].head(max_samples).reset_index(drop=True)

        self.df = df
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        deg = load_rgb_float(self.processed_root / row["degraded_path"])
        clean = load_rgb_float(self.processed_root / row["clean_path"])

        if self.patch_size is not None:
            h, w, _ = clean.shape
            ps = self.patch_size
            # Pad if image is smaller than patch_size
            if h < ps or w < ps:
                pad_h = max(0, ps - h)
                pad_w = max(0, ps - w)
                deg = np.pad(deg, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                clean = np.pad(clean, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                h, w, _ = clean.shape

            top = self.rng.randint(0, h - ps)
            left = self.rng.randint(0, w - ps)
            deg = deg[top : top + ps, left : left + ps]
            clean = clean[top : top + ps, left : left + ps]

        if self.augment:
            if self.rng.random() < 0.5:
                deg = np.ascontiguousarray(deg[:, ::-1, :])
                clean = np.ascontiguousarray(clean[:, ::-1, :])
            if self.rng.random() < 0.5:
                deg = np.ascontiguousarray(deg[::-1, :, :])
                clean = np.ascontiguousarray(clean[::-1, :, :])
            k = self.rng.randint(0, 3)
            if k > 0:
                deg = np.ascontiguousarray(np.rot90(deg, k))
                clean = np.ascontiguousarray(np.rot90(clean, k))

        deg_t = torch.from_numpy(deg.transpose(2, 0, 1).copy()).float()
        clean_t = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float()
        return {"degraded": deg_t, "clean": clean_t}
