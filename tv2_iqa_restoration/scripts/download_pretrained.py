"""Download official pretrained checkpoints for Baseline 2 (Restormer + FBCNN)."""

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRETRAINED_DIR = PROJECT_ROOT / "pretrained"

WEIGHTS = {
    "gaussian_color_denoising_blind.pth": (
        "https://github.com/swz30/Restormer/releases/download/v1.0/gaussian_color_denoising_blind.pth"
    ),
    "single_image_defocus_deblurring.pth": (
        "https://github.com/swz30/Restormer/releases/download/v1.0/single_image_defocus_deblurring.pth"
    ),
    "fbcnn_color.pth": (
        "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth"
    ),
}


def main() -> None:
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in WEIGHTS.items():
        dst = PRETRAINED_DIR / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"[SKIP] {name} already exists ({dst.stat().st_size / 1024**2:.1f} MB)")
            continue
        print(f"[DOWN] Downloading {name} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"  -> Saved {dst} ({dst.stat().st_size / 1024**2:.1f} MB)")


if __name__ == "__main__":
    main()
