"""Run restoration baseline inference on TV2_clean_degraded_pairs.csv.

Preserves image_id, variant_id, and exact original (H, W) via reflect-pad + unpad.
Saves restored PNGs and metadata CSV with checkpoint_id, seed, and inference time.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float, numpy_to_tensor, pad_to_multiple, save_rgb_uint8, tensor_to_numpy, unpad
from src.restoration import NAFNet


def restore_full_or_tiled(
    model: torch.nn.Module,
    img_t: torch.Tensor,
    pad_multiple: int,
    use_amp: bool,
    tile_size: int = 0,
    tile_overlap: int = 32,
) -> torch.Tensor:
    _, _, orig_h, orig_w = img_t.shape
    device = img_t.device

    if tile_size <= 0 or (orig_h <= tile_size and orig_w <= tile_size):
        padded, orig_hw = pad_to_multiple(img_t, multiple=pad_multiple)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(padded)
        return unpad(out.float(), orig_hw).clamp(0.0, 1.0)

    # Tiled inference for tight VRAM
    stride = tile_size - tile_overlap
    h_idx_list = list(range(0, max(1, orig_h - tile_size + 1), stride))
    w_idx_list = list(range(0, max(1, orig_w - tile_size + 1), stride))
    if h_idx_list[-1] + tile_size < orig_h:
        h_idx_list.append(max(0, orig_h - tile_size))
    if w_idx_list[-1] + tile_size < orig_w:
        w_idx_list.append(max(0, orig_w - tile_size))

    output = torch.zeros_like(img_t, dtype=torch.float32)
    weight = torch.zeros_like(img_t, dtype=torch.float32)

    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            h_end = min(h_idx + tile_size, orig_h)
            w_end = min(w_idx + tile_size, orig_w)
            patch = img_t[:, :, h_idx:h_end, w_idx:w_end]
            padded, orig_hw = pad_to_multiple(patch, multiple=pad_multiple)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                pred_patch = model(padded)
            pred_patch = unpad(pred_patch.float(), orig_hw)
            output[:, :, h_idx:h_end, w_idx:w_end] += pred_patch
            weight[:, :, h_idx:h_end, w_idx:w_end] += 1.0

    return (output / weight).clamp(0.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run restoration inference and save outputs + metadata.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "restoration_config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pth checkpoint (default: best.pth).")
    parser.add_argument("--splits", nargs="+", default=None, help="Splits to restore (default from config).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit for quick test.")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true", help="Skip variant_ids already in metadata CSV.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ncfg = cfg["nafnet_finetune"]
    icfg = cfg["inference"]
    model_name = ncfg["model_name"]
    splits = args.splits or icfg["splits"]
    use_amp = bool(icfg["use_amp"])
    pad_multiple = int(ncfg["pad_multiple"])
    tile_size = int(icfg.get("tile_size", 0))
    tile_overlap = int(icfg.get("tile_overlap", 32))

    ckpt_path = args.checkpoint or (REPO_ROOT / ncfg["checkpoint_dir"] / "best.pth")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch", ncfg["arch"])
    seed = ckpt.get("seed", cfg["seed"])
    checkpoint_id = f"{model_name}__epoch{ckpt.get('epoch', 'na')}_psnr{ckpt.get('best_psnr', 0):.2f}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NAFNet(**arch).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    pairs_csv = REPO_ROOT / cfg["dataset"]["pairs_csv"]
    out_img_root = REPO_ROOT / icfg["output_dir"] / model_name
    meta_dir = REPO_ROOT / icfg["metadata_dir"]
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = meta_dir / f"{model_name}_metadata.csv"

    df = pd.read_csv(pairs_csv, dtype=str)
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    if args.max_samples is not None:
        df = df.head(args.max_samples).reset_index(drop=True)

    done_ids = set()
    records = []
    if args.resume and meta_csv.exists():
        prev_df = pd.read_csv(meta_csv, dtype=str)
        done_ids = set(prev_df["variant_id"].tolist())
        records = prev_df.to_dict("records")
        print(f"Resuming: {len(done_ids)} variants already restored.")

    pending = df[~df["variant_id"].isin(done_ids)].reset_index(drop=True)
    print(f"Restoring {len(pending)} variants with {model_name} ({checkpoint_id}) on {device}")

    t_start = time.perf_counter()
    with torch.no_grad():
        for idx, row in enumerate(tqdm(pending.itertuples(index=False), total=len(pending), desc="Restore")):
            deg_rgb = load_rgb_float(processed_root / row.degraded_path)
            img_t = numpy_to_tensor(deg_rgb, device=device)

            t0 = time.perf_counter()
            out_t = restore_full_or_tiled(
                model, img_t, pad_multiple=pad_multiple, use_amp=use_amp,
                tile_size=tile_size, tile_overlap=tile_overlap,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            out_np = tensor_to_numpy(out_t)
            rel_out = Path(row.degradation) / f"severity_{row.severity}" / row.dataset / row.split / f"{row.image_id}.png"
            abs_out = out_img_root / rel_out
            save_rgb_uint8(out_np, abs_out)

            records.append(
                {
                    "dataset": row.dataset,
                    "split": row.split,
                    "image_id": row.image_id,
                    "variant_id": row.variant_id,
                    "model_name": model_name,
                    "degradation": row.degradation,
                    "severity": row.severity,
                    "parameter_value": row.parameter_value,
                    "clean_path": row.clean_path,
                    "degraded_path": row.degraded_path,
                    "restored_path": str(Path("outputs/restored") / model_name / rel_out).replace("\\", "/"),
                    "checkpoint_id": checkpoint_id,
                    "seed": str(seed),
                    "infer_ms": round(infer_ms, 2),
                }
            )

            if (idx + 1) % args.save_every == 0:
                pd.DataFrame(records).to_csv(meta_csv, index=False)

    out_df = pd.DataFrame(records)
    out_df.to_csv(meta_csv, index=False)
    total_s = time.perf_counter() - t_start
    avg_ms = pd.to_numeric(out_df["infer_ms"]).mean() if len(out_df) else 0.0
    print(f"\nDone in {total_s:.1f}s (avg {avg_ms:.1f} ms/img). Metadata saved to: {meta_csv}")


if __name__ == "__main__":
    main()
