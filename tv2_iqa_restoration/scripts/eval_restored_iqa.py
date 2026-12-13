"""Evaluate IQA (PSNR, SSIM, LPIPS, DISTS) on restored images using the shared IQAEvaluator."""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float
from src.iqa import IQAEvaluator
from scripts.run_iqa_benchmark import summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute IQA metrics for restored images.")
    parser.add_argument("--iqa-config", type=Path, default=PROJECT_ROOT / "configs" / "iqa_config.yaml")
    parser.add_argument("--metadata-csv", type=Path, required=True, help="Restoration metadata CSV.")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    with open(args.iqa_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    out_dir = REPO_ROOT / cfg["output"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_df = pd.read_csv(args.metadata_csv, dtype=str)
    model_name = meta_df["model_name"].iloc[0]

    per_image_path = out_dir / f"{model_name}_iqa_per_image.csv"
    summary_path = out_dir / f"{model_name}_iqa_summary.csv"

    done_ids = set()
    records = []
    if args.resume and per_image_path.exists():
        prev_df = pd.read_csv(per_image_path, dtype={"image_id": str, "variant_id": str, "severity": str})
        done_ids = set(prev_df["variant_id"].tolist())
        records = prev_df.to_dict("records")
        print(f"Resuming: {len(done_ids)} variants already evaluated.")

    pending = meta_df[~meta_df["variant_id"].isin(done_ids)].reset_index(drop=True)
    print(f"Evaluating {len(pending)} restored images for model={model_name}")

    evaluator = IQAEvaluator(
        device=cfg["iqa"]["device"],
        lpips_net=cfg["iqa"]["metrics"]["lpips"]["net"],
        ssim_win_size=cfg["iqa"]["metrics"]["ssim"]["win_size"],
    )

    last_clean_path = None
    last_clean_rgb = None
    t0 = time.perf_counter()

    for idx, row in enumerate(tqdm(pending.itertuples(index=False), total=len(pending), desc=f"IQA-{model_name}")):
        clean_path = processed_root / row.clean_path
        if clean_path != last_clean_path:
            last_clean_rgb = load_rgb_float(clean_path)
            last_clean_path = clean_path

        rest_rgb = load_rgb_float(PROJECT_ROOT / row.restored_path)
        scores = evaluator.compute(last_clean_rgb, rest_rgb)

        records.append(
            {
                "dataset": row.dataset,
                "split": row.split,
                "image_id": row.image_id,
                "variant_id": row.variant_id,
                "model_name": row.model_name,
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
    print(f"\nDone in {time.perf_counter() - t0:.1f}s. Saved:\n  {per_image_path}\n  {summary_path}")


if __name__ == "__main__":
    main()
