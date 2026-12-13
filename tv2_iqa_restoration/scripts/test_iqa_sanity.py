"""Sanity tests for TV2 IQA pipeline (PSNR, SSIM, LPIPS, DISTS).

Verifies:
1. Self-comparison (clean vs clean) yields SSIM=1, LPIPS=0, DISTS=0, PSNR=inf.
2. Monotonic degradation across severity 1 -> 4 for all 3 degradation types on a sample image.
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_float
from src.iqa import IQAEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IQA sanity checks on sample images.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "iqa_config.yaml",
    )
    parser.add_argument("--image-id", type=str, default=None, help="Optional image_id to test.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    processed_root = REPO_ROOT / cfg["dataset"]["processed_root"]
    pairs_csv = REPO_ROOT / cfg["dataset"]["pairs_csv"]

    df = pd.read_csv(pairs_csv, dtype=str)
    df["severity_int"] = df["severity"].astype(int)

    target_id = args.image_id or df["image_id"].iloc[0]
    sub = df[df["image_id"] == target_id].sort_values(["degradation", "severity_int"])
    if sub.empty:
        raise ValueError(f"image_id '{target_id}' not found in {pairs_csv}")

    evaluator = IQAEvaluator(
        device=cfg["iqa"]["device"],
        lpips_net=cfg["iqa"]["metrics"]["lpips"]["net"],
        ssim_win_size=cfg["iqa"]["metrics"]["ssim"]["win_size"],
    )
    print(f"Using device: {evaluator.device} | LPIPS net: {evaluator.lpips_net}")
    print(f"Testing image_id: {target_id}")

    clean_path = processed_root / sub["clean_path"].iloc[0]
    clean_rgb = load_rgb_float(clean_path)
    print(f"Image shape (H, W, C): {clean_rgb.shape}")

    # 1. Self-check (clean vs clean)
    self_scores = evaluator.compute(clean_rgb, clean_rgb)
    print("\n[Test 1] Clean vs Clean:", self_scores)
    assert math.isinf(self_scores["psnr"]), f"Expected inf PSNR, got {self_scores['psnr']}"
    assert abs(self_scores["ssim"] - 1.0) < 1e-5, f"Expected SSIM=1.0, got {self_scores['ssim']}"
    assert self_scores["lpips"] < 1e-5, f"Expected LPIPS~0, got {self_scores['lpips']}"
    assert self_scores["dists"] < 1e-5, f"Expected DISTS~0, got {self_scores['dists']}"
    print("  -> PASS")

    # 2. Monotonicity across severities 1 -> 4
    print("\n[Test 2] Degradation severity 1 -> 4:")
    print(f"{'degradation':<18} {'sev':>3} {'PSNR':>8} {'SSIM':>8} {'LPIPS':>8} {'DISTS':>8}")
    print("-" * 58)

    for deg, grp in sub.groupby("degradation", sort=True):
        grp = grp.sort_values("severity_int")
        psnrs, ssims, lpipss, distss = [], [], [], []
        for _, row in grp.iterrows():
            deg_rgb = load_rgb_float(processed_root / row["degraded_path"])
            m = evaluator.compute(clean_rgb, deg_rgb)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            lpipss.append(m["lpips"])
            distss.append(m["dists"])
            print(
                f"{deg:<18} {row['severity']:>3} "
                f"{m['psnr']:>8.3f} {m['ssim']:>8.4f} {m['lpips']:>8.4f} {m['dists']:>8.4f}"
            )
        assert all(psnrs[i] > psnrs[i + 1] for i in range(len(psnrs) - 1)), f"{deg}: PSNR not strictly decreasing"
        assert all(ssims[i] > ssims[i + 1] for i in range(len(ssims) - 1)), f"{deg}: SSIM not strictly decreasing"
        assert all(lpipss[i] < lpipss[i + 1] for i in range(len(lpipss) - 1)), f"{deg}: LPIPS not strictly increasing"
        assert all(distss[i] < distss[i + 1] for i in range(len(distss) - 1)), f"{deg}: DISTS not strictly increasing"

    print("\nAll sanity checks PASSED.")


if __name__ == "__main__":
    main()
