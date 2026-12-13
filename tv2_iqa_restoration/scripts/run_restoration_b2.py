"""Run Baseline 2 (pretrained Restormer + FBCNN, oracle-routed by degradation) on the pairs CSV.

Output layout and metadata schema match run_restoration.py (NAFNet-FT) so eval_restored_iqa.py works unchanged.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float, numpy_to_tensor, save_rgb_uint8, tensor_to_numpy  # noqa: E402
from src.restoration.pretrained_router import PretrainedRouter  # noqa: E402

DEG_ORDER = {"gaussian_noise": 0, "gaussian_blur": 1, "jpeg_compression": 2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline 2: pretrained Restormer + FBCNN inference.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "restoration_config.yaml")
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--degradations", nargs="+", default=None, help="Optional subset of degradations.")
    parser.add_argument("--max-per-group", type=int, default=None,
                        help="Smoke test: max images per (degradation, severity).")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    bcfg = cfg["baseline2_pretrained"]
    icfg = cfg["inference"]
    model_name = bcfg["model_name"]
    splits = args.splits or icfg["splits"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    router = PretrainedRouter(
        weights_dir=REPO_ROOT / bcfg["weights_dir"],
        device=device,
        pad_multiple=int(bcfg["pad_multiple"]),
        tile_size=int(bcfg["tile_size"]),
        tile_overlap=int(bcfg["tile_overlap"]),
        use_amp=bool(bcfg["use_amp"]),
    )

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    df = pd.read_csv(REPO_ROOT / cfg["dataset"]["pairs_csv"], dtype=str)
    df = df[df["split"].isin(splits)]
    if args.degradations:
        df = df[df["degradation"].isin(args.degradations)]
    if args.max_per_group:
        df = df.groupby(["degradation", "severity"], group_keys=False).head(args.max_per_group)
    # Group by degradation so only one sub-model sits in VRAM at a time
    df = df.assign(_o=df["degradation"].map(DEG_ORDER), _s=df["severity"].astype(int))
    df = df.sort_values(["_o", "_s", "image_id"]).drop(columns=["_o", "_s"]).reset_index(drop=True)

    meta_dir = REPO_ROOT / icfg["metadata_dir"]
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_csv = meta_dir / f"{model_name}_metadata.csv"
    out_img_root = REPO_ROOT / icfg["output_dir"] / model_name

    records, done = [], set()
    if args.resume and meta_csv.exists():
        prev = pd.read_csv(meta_csv, dtype=str)
        records, done = prev.to_dict("records"), set(prev["variant_id"])
        print(f"Resuming: {len(done)} variants already restored.")
    pending = df[~df["variant_id"].isin(done)].reset_index(drop=True)
    print(f"Restoring {len(pending)} variants with {model_name} on {device}")

    t_start = time.perf_counter()
    n_tiled = 0
    for idx, row in enumerate(tqdm(pending.itertuples(index=False), total=len(pending), desc="Restore-B2")):
        x = numpy_to_tensor(load_rgb_float(processed_root / row.degraded_path), device=device)
        t0 = time.perf_counter()
        out, tiled = router.restore(x, row.degradation)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        n_tiled += int(tiled)

        rel_out = Path(row.degradation) / f"severity_{row.severity}" / row.dataset / row.split / f"{row.image_id}.png"
        save_rgb_uint8(tensor_to_numpy(out), out_img_root / rel_out)

        records.append({
            "dataset": row.dataset, "split": row.split, "image_id": row.image_id,
            "variant_id": row.variant_id, "model_name": model_name,
            "degradation": row.degradation, "severity": row.severity,
            "parameter_value": row.parameter_value,
            "clean_path": row.clean_path, "degraded_path": row.degraded_path,
            "restored_path": str(Path("outputs/restored") / model_name / rel_out).replace("\\", "/"),
            "checkpoint_id": router.checkpoint_id(row.degradation),
            "seed": "na",
            "infer_ms": round(infer_ms, 2),
            "tiled": int(tiled),
            "fbcnn_pred_qf": "" if router.last_pred_qf is None else round(router.last_pred_qf, 2),
        })
        if (idx + 1) % args.save_every == 0:
            pd.DataFrame(records).to_csv(meta_csv, index=False)
        if device.type == "cuda" and (idx + 1) % 20 == 0:
            torch.cuda.empty_cache()

    out_df = pd.DataFrame(records)
    out_df.to_csv(meta_csv, index=False)
    total = time.perf_counter() - t_start
    print(f"\nDone in {total:.1f}s | tiled fallbacks: {n_tiled} | metadata: {meta_csv}")
    if len(out_df):
        print(out_df.assign(infer_ms=pd.to_numeric(out_df["infer_ms"]))
              .groupby("degradation")["infer_ms"].mean().round(1).to_string())


if __name__ == "__main__":
    main()
