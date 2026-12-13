"""Generate TV2 Milestone M2 comparison tables, metric curves, and visual example grids."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.image_io import load_rgb_uint8  # noqa: E402


def build_comparison_table(iqa_dir: Path) -> pd.DataFrame:
    deg = pd.read_csv(iqa_dir / "degraded_iqa_summary.csv")
    naf = pd.read_csv(iqa_dir / "nafnet_w32_multideg_iqa_summary.csv")
    b2 = pd.read_csv(iqa_dir / "restormer_fbcnn_pretrained_iqa_summary.csv")

    deg = deg[deg["split"] == "test"].copy()
    naf = naf[naf["split"] == "test"].copy()
    b2 = b2[b2["split"] == "test"].copy()

    keys = ["split", "degradation", "severity"]
    cols = ["psnr_mean", "psnr_std", "ssim_mean", "ssim_std", "lpips_mean", "lpips_std", "dists_mean", "dists_std"]

    merged = (
        deg[keys + ["psnr_count"] + cols]
        .rename(columns={"psnr_count": "n_images", **{c: f"deg_{c}" for c in cols}})
        .merge(naf[keys + cols].rename(columns={c: f"naf_{c}" for c in cols}), on=keys)
        .merge(b2[keys + cols].rename(columns={c: f"b2_{c}" for c in cols}), on=keys)
    )
    merged["severity_int"] = merged["severity"].astype(int)
    merged = merged.sort_values(["degradation", "severity_int"]).drop(columns=["severity_int"]).reset_index(drop=True)

    # Deltas vs degraded (positive = improvement for PSNR/SSIM; negative = improvement for LPIPS/DISTS)
    for m in ["psnr", "ssim", "lpips", "dists"]:
        merged[f"delta_naf_{m}"] = merged[f"naf_{m}_mean"] - merged[f"deg_{m}_mean"]
        merged[f"delta_b2_{m}"] = merged[f"b2_{m}_mean"] - merged[f"deg_{m}_mean"]

    out_csv = iqa_dir / "iqa_comparison_test.csv"
    merged.to_csv(out_csv, index=False)
    print(f"Saved comparison table: {out_csv} ({len(merged)} rows)")
    return merged


def plot_iqa_curves(comp: pd.DataFrame, fig_dir: Path) -> None:
    degs = ["gaussian_noise", "gaussian_blur", "jpeg_compression"]
    deg_titles = {
        "gaussian_noise": "Gaussian Noise\n(σ = 15, 25, 40, 60)",
        "gaussian_blur": "Gaussian Blur\n(σ = 1.5, 3.0, 4.5, 6.0)",
        "jpeg_compression": "JPEG Compression\n(Q = 40, 20, 10, 5)",
    }
    metrics = [
        ("psnr", "PSNR (dB) ↑"),
        ("ssim", "SSIM ↑"),
        ("lpips", "LPIPS (Alex) ↓"),
        ("dists", "DISTS ↓"),
    ]

    fig, axes = plt.subplots(len(degs), len(metrics), figsize=(15, 9.5), sharex=True)
    for r, d in enumerate(degs):
        sub = comp[comp["degradation"] == d].sort_values("severity")
        sevs = sub["severity"].astype(int).values
        for c, (m, label) in enumerate(metrics):
            ax = axes[r, c]
            ax.plot(sevs, sub[f"deg_{m}_mean"], "o--", color="#7f8c8d", label="Degraded (E2)", linewidth=1.8)
            ax.plot(sevs, sub[f"naf_{m}_mean"], "s-", color="#2980b9", label="NAFNet-FT (B1)", linewidth=2.0)
            ax.plot(sevs, sub[f"b2_{m}_mean"], "^-", color="#e67e22", label="Restormer/FBCNN (B2)", linewidth=2.0)
            ax.set_xticks([1, 2, 3, 4])
            ax.grid(True, linestyle=":", alpha=0.6)
            if r == 0:
                ax.set_title(label, fontsize=11, fontweight="bold")
            if c == 0:
                ax.set_ylabel(deg_titles[d], fontsize=10, fontweight="bold")
            if r == len(degs) - 1:
                ax.set_xlabel("Severity")
            if r == 0 and c == len(metrics) - 1:
                ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("TV2 — IQA Comparison Across Degradations & Severities (VOC2007 Test, N=500/point)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = fig_dir / "iqa_curves_by_severity.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved curves figure: {out_path}")


def plot_visual_examples(iqa_dir: Path, fig_dir: Path) -> None:
    processed_root = REPO_ROOT / "Task_Aware_Image_Restoration_dataset" / "processed_dataset"
    naf_meta = pd.read_csv(PROJECT_ROOT / "outputs" / "restoration" / "nafnet_w32_multideg_metadata.csv", dtype=str).set_index("variant_id")
    b2_meta = pd.read_csv(PROJECT_ROOT / "outputs" / "restoration" / "restormer_fbcnn_pretrained_metadata.csv", dtype=str).set_index("variant_id")

    deg_iqa = pd.read_csv(iqa_dir / "degraded_iqa_per_image.csv", dtype={"variant_id": str})
    naf_iqa = pd.read_csv(iqa_dir / "nafnet_w32_multideg_iqa_per_image.csv", dtype={"variant_id": str}).set_index("variant_id")
    b2_iqa = pd.read_csv(iqa_dir / "restormer_fbcnn_pretrained_iqa_per_image.csv", dtype={"variant_id": str}).set_index("variant_id")

    # Pick first test image_id and showcase 5 informative cases (good + failure/trade-off)
    sample_id = deg_iqa["image_id"].iloc[0]
    cases = [
        (f"{sample_id}__gaussian_noise_s4", "Noise s4 (σ=60)\nStrong recovery"),
        (f"{sample_id}__gaussian_blur_s2", "Blur s2 (σ=3.0)\nIn-domain FT vs Defocus"),
        (f"{sample_id}__gaussian_blur_s4", "Blur s4 (σ=6.0)\nHard failure case"),
        (f"{sample_id}__jpeg_compression_s1", "JPEG s1 (Q=40)\nPixel vs LPIPS trade-off"),
        (f"{sample_id}__jpeg_compression_s4", "JPEG s4 (Q=5)\nSevere blocking removal"),
    ]

    fig, axes = plt.subplots(len(cases), 4, figsize=(13.5, 3.2 * len(cases)))
    deg_iqa_idx = deg_iqa.set_index("variant_id")

    for r, (vid, row_label) in enumerate(cases):
        m_naf = naf_meta.loc[vid]
        m_b2 = b2_meta.loc[vid]

        clean_img = load_rgb_uint8(processed_root / m_naf["clean_path"])
        deg_img = load_rgb_uint8(processed_root / m_naf["degraded_path"])
        naf_img = load_rgb_uint8(PROJECT_ROOT / m_naf["restored_path"])
        b2_img = load_rgb_uint8(PROJECT_ROOT / m_b2["restored_path"])

        # Center crop 224x224 so fine textures/artifacts are clearly visible
        h, w, _ = clean_img.shape
        ch, cw = min(224, h), min(224, w)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        crops = [
            (clean_img[y0:y0 + ch, x0:x0 + cw], "Clean Reference"),
            (
                deg_img[y0:y0 + ch, x0:x0 + cw],
                f"Degraded\nPSNR={deg_iqa_idx.loc[vid, 'psnr']:.2f} | LPIPS={deg_iqa_idx.loc[vid, 'lpips']:.3f}",
            ),
            (
                naf_img[y0:y0 + ch, x0:x0 + cw],
                f"NAFNet-FT\nPSNR={naf_iqa.loc[vid, 'psnr']:.2f} | LPIPS={naf_iqa.loc[vid, 'lpips']:.3f}",
            ),
            (
                b2_img[y0:y0 + ch, x0:x0 + cw],
                f"Restormer/FBCNN\nPSNR={b2_iqa.loc[vid, 'psnr']:.2f} | LPIPS={b2_iqa.loc[vid, 'lpips']:.3f}",
            ),
        ]
        for c, (crop, title) in enumerate(crops):
            ax = axes[r, c]
            ax.imshow(crop)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9.5, fontweight="bold")

    fig.suptitle(f"Visual Comparison ({sample_id}, 224×224 center crop)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = fig_dir / "visual_examples_grid.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved visual grid: {out_path}")


def main() -> None:
    iqa_dir = PROJECT_ROOT / "outputs" / "iqa"
    fig_dir = PROJECT_ROOT / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp = build_comparison_table(iqa_dir)
    plot_iqa_curves(comp, fig_dir)
    plot_visual_examples(iqa_dir, fig_dir)


if __name__ == "__main__":
    main()
