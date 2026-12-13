"""Run Full-Reference IQA benchmark (PSNR, SSIM, LPIPS, DISTS) on TV2_clean_degraded_pairs.csv."""

import argparse
import sys
import time
from pathlib import Path
from typing import List

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float
from src.iqa import IQAEvaluator


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["psnr", "ssim", "lpips", "dists"]
    grouped = (
        df.groupby(["split", "degradation", "severity"], as_index=False)[metrics]
        .agg(["count", "mean", "std"])
    )
    # Flatten MultiIndex columns
    flat_cols: List[str] = []
    for col in grouped.columns:
        if isinstance(col, tuple):
            flat_cols.append(col[0] if col[1] == "" else f"{col[0]}_{col[1]}")
        else:
            flat_cols.append(str(col))
    grouped.columns = flat_cols
    grouped["severity_int"] = grouped["severity"].astype(int)
    grouped = grouped.sort_values(["split", "degradation", "severity_int"]).drop(columns=["severity_int"])
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute IQA metrics for clean-degraded pairs.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "iqa_config.yaml")
    parser.add_argument("--splits", nargs="+", default=["test", "val", "train"], help="Splits to evaluate.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit for quick test.")
    parser.add_argument("--save-every", type=int, default=200, help="Checkpoint interval in rows.")
    parser.add_argument("--resume", action="store_true", help="Skip variant_ids already in output CSV.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    pairs_csv = REPO_ROOT / cfg["dataset"]["pairs_csv"]
    out_dir = REPO_ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    per_image_path = out_dir / cfg["output"]["per_image_csv"]
    summary_path = out_dir / cfg["output"]["summary_csv"]

    df = pd.read_csv(pairs_csv, dtype=str)
    df = df[df["split"].isin(args.splits)].reset_index(drop=True)
    if args.max_samples is not None:
        df = df.head(args.max_samples).reset_index(drop=True)

    done_ids = set()
    existing_rows = []
    if args.resume and per_image_path.exists():
        prev_df = pd.read_csv(per_image_path, dtype={"image_id": str, "variant_id": str, "severity": str})
        done_ids = set(prev_df["variant_id"].tolist())
        existing_rows = prev_df.to_dict("records")
        print(f"Resuming: {len(done_ids)} variants already computed.")

    pending = df[~df["variant_id"].isin(done_ids)].reset_index(drop=True)
    print(f"Pending variants to evaluate: {len(pending)} (splits={args.splits})")

    evaluator = IQAEvaluator(
        device=cfg["iqa"]["device"],
        lpips_net=cfg["iqa"]["metrics"]["lpips"]["net"],
        ssim_win_size=cfg["iqa"]["metrics"]["ssim"]["win_size"],
    )
    print(f"IQA device: {evaluator.device} | LPIPS net: {evaluator.lpips_net}")

    # Cache last loaded clean image to avoid redundant disk reads across 12 variants of same image_id
    last_clean_path = None
    last_clean_rgb = None
    records = list(existing_rows)
    t0 = time.perf_counter()

    for idx, row in enumerate(tqdm(pending.itertuples(index=False), total=len(pending), desc="IQA")):
        clean_path = processed_root / row.clean_path
        if clean_path != last_clean_path:
            last_clean_rgb = load_rgb_float(clean_path)
            last_clean_path = clean_path

        deg_rgb = load_rgb_float(processed_root / row.degraded_path)
        scores = evaluator.compute(last_clean_rgb, deg_rgb)

        records.append(
            {
                "dataset": row.dataset,
                "split": row.split,
                "image_id": row.image_id,
                "variant_id": row.variant_id,
                "degradation": row.degradation,
                "severity": row.severity,
                "parameter_value": row.parameter_value,
                "psnr": scores["psnr"],
                "ssim": scores["ssim"],
                "lpips": scores["lpips"],
                "dists": scores["dists"],
            }
        )

        if (idx + 1) % args.save_every == 0:
            pd.DataFrame(records).to_csv(per_image_path, index=False)

    out_df = pd.DataFrame(records)
    out_df.to_csv(per_image_path, index=False)

    summary_df = summarize(out_df)
    summary_df.to_csv(summary_path, index=False)

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. Saved:")
    print(f"  Per-image: {per_image_path} ({len(out_df)} rows)")
    print(f"  Summary:   {summary_path} ({len(summary_df)} rows)")


if __name__ == "__main__":
    main()
