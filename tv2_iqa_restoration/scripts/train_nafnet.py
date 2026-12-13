"""Fine-tune NAFNet-width32 on TV1's multi-degradation train/val splits (Option B).

Saves best.pth (by val PSNR) and last.pth (for --resume) without overwriting best.
"""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import pad_to_multiple, unpad
from src.restoration import NAFNet
from src.restoration.dataset import PairedRestorationDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.mean(torch.sqrt((pred - target) ** 2 + eps ** 2))


def batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = pred.clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0.0:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    pad_multiple: int,
    use_amp: bool,
) -> float:
    model.eval()
    psnrs = []
    with torch.no_grad():
        for batch in val_loader:
            deg = batch["degraded"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            padded, orig_hw = pad_to_multiple(deg, multiple=pad_multiple)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                out = model(padded)
            out = unpad(out, orig_hw)
            psnrs.append(batch_psnr(out.float(), clean.float()))
    return float(np.mean(psnrs)) if psnrs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/fine-tune NAFNet-width32 on TV1 dataset.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "restoration_config.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs in config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size in config.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional cap for smoke test.")
    parser.add_argument("--val-max-samples", type=int, default=None, help="Override val_max_samples.")
    parser.add_argument("--pretrained", type=Path, default=None, help="Optional pretrained .pth to initialize from.")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pth in checkpoint_dir.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    set_seed(seed)

    ncfg = cfg["nafnet_finetune"]
    tcfg = ncfg["train"]

    epochs = args.epochs or int(tcfg["epochs"])
    batch_size = args.batch_size or int(tcfg["batch_size"])
    val_max_samples = args.val_max_samples or tcfg.get("val_max_samples", 300)
    use_amp = bool(tcfg["use_amp"])
    pad_multiple = int(ncfg["pad_multiple"])

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    pairs_csv = REPO_ROOT / cfg["dataset"]["pairs_csv"]
    ckpt_dir = REPO_ROOT / ncfg["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv = REPO_ROOT / ncfg["log_csv"]
    log_csv.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {ncfg['model_name']} on device={device} | AMP={use_amp} | batch_size={batch_size}")

    train_ds = PairedRestorationDataset(
        pairs_csv=pairs_csv,
        processed_root=processed_root,
        split="train",
        patch_size=int(tcfg["patch_size"]),
        augment=True,
        max_samples=args.max_train_samples,
        seed=seed,
    )
    val_ds = PairedRestorationDataset(
        pairs_csv=pairs_csv,
        processed_root=processed_root,
        split="val",
        patch_size=None,
        augment=False,
        max_samples=val_max_samples,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(tcfg["num_workers"]),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = NAFNet(**ncfg["arch"]).to(device)
    if args.pretrained is not None and args.pretrained.exists():
        sd = torch.load(args.pretrained, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "params" in sd:
            sd = sd["params"]
        elif isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd, strict=True)
        print(f"Loaded pretrained weights from {args.pretrained}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        betas=(0.9, 0.9),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(tcfg["min_lr"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    start_epoch = 1
    best_psnr = -1.0
    history = []

    last_ckpt = ckpt_dir / "last.pth"
    best_ckpt = ckpt_dir / "best.pth"

    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        if log_csv.exists():
            history = pd.read_csv(log_csv).to_dict("records")
        print(f"Resumed from epoch {start_epoch - 1} (best_psnr={best_psnr:.3f})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            deg = batch["degraded"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                pred = model(deg)
                loss = charbonnier_loss(pred, clean)

            scaler.scale(loss).backward()
            if float(tcfg["grad_clip"]) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        val_psnr = evaluate_val(model, val_loader, device, pad_multiple, use_amp)
        elapsed = time.perf_counter() - t0
        cur_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.5f} | "
            f"val_psnr={val_psnr:.3f} dB | lr={cur_lr:.2e} | {elapsed:.1f}s"
        )

        is_best = val_psnr > best_psnr
        if is_best:
            best_psnr = val_psnr
            torch.save(
                {
                    "epoch": epoch,
                    "best_psnr": best_psnr,
                    "model_name": ncfg["model_name"],
                    "arch": ncfg["arch"],
                    "seed": seed,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )

        torch.save(
            {
                "epoch": epoch,
                "best_psnr": best_psnr,
                "model_name": ncfg["model_name"],
                "arch": ncfg["arch"],
                "seed": seed,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            },
            last_ckpt,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_psnr": val_psnr,
                "best_psnr": best_psnr,
                "lr": cur_lr,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        pd.DataFrame(history).to_csv(log_csv, index=False)

    print(f"\nTraining finished. Best val_psnr = {best_psnr:.3f} dB | Saved: {best_ckpt}")


if __name__ == "__main__":
    main()
