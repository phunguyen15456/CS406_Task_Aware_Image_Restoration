# Bàn giao TV2 — IQA & Image Restoration Baselines (Mốc M2)

Tài liệu này quy định chuẩn tiền xử lý ảnh, cách sử dụng module IQA dùng chung, và danh mục kết quả khôi phục ảnh (Thí nghiệm E2 & E3) để **TV3** và **TV4** tích hợp trực tiếp.

---

## 1. Quy ước Preprocessing bắt buộc (TV2 / TV3 / TV4 dùng chung)

Để đồng bộ với dữ liệu của TV1 (`Task_Aware_Image_Restoration_dataset/configs/degradation_config.yaml`) và không làm lệch tọa độ bounding box XML:

1. **Không gian màu & kiểu dữ liệu:** Đọc ảnh gốc/suy giảm/khôi phục sang **RGB 3 kênh** (ảnh xám 1 kênh chuyển sang RGB bằng `Image.convert("RGB")`), chuẩn hóa về `float32` trong miền `[0.0, 1.0]` (`uint8 / 255.0`).
2. **Không EXIF transpose:** Tuyệt đối không gọi `ImageOps.exif_transpose()`.
3. **Không resize / không crop mất biên:** Ảnh VOC2007 có kích thước `(H, W)` khác nhau. Khi đưa qua mạng khôi phục yêu cầu kích thước chia hết cho $M$ ($M=16$ với NAFNet, $M=8$ với Restormer/FBCNN), dùng **reflect-pad** ở cạnh phải/dưới rồi **crop lại đúng `(H, W)` gốc**:
   ```python
   from src.image_io import load_rgb_float, numpy_to_tensor, pad_to_multiple, unpad, tensor_to_numpy

   rgb = load_rgb_float(img_path)                 # (H, W, 3) float32 in [0, 1]
   x = numpy_to_tensor(rgb, device="cuda")        # (1, 3, H, W)
   x_pad, orig_hw = pad_to_multiple(x, multiple=16)
   out = unpad(model(x_pad), orig_hw).clamp(0, 1) # Khớp chính xác (H, W) gốc
   ```
4. **Đọc CSV:** Luôn truyền `dtype=str` khi dùng `pandas.read_csv(...)` để bảo toàn `image_id` và `source_image_id`.

---

## 2. Module đánh giá IQA dùng chung (`PSNR`, `SSIM`, `LPIPS`, `DISTS`)

TV3 và TV4 gọi trực tiếp class `IQAEvaluator` tại `tv2_iqa_restoration/src/iqa/metrics.py` (cấu hình tại `configs/iqa_config.yaml`):

| Metric | Chiều tốt hơn | Thư viện & Cấu hình cố định | Miền đầu vào |
|---|---|---|---|
| `PSNR` | Cao hơn (↑) | `skimage.metrics.peak_signal_noise_ratio(data_range=1.0)` trên RGB | `[0.0, 1.0]` |
| `SSIM` | Cao hơn (↑) | `skimage.metrics.structural_similarity(data_range=1.0, channel_axis=2, gaussian_weights=True, win_size=11)` | `[0.0, 1.0]` |
| `LPIPS` | Thấp hơn (↓) | `lpips.LPIPS(net="alex")` (AlexNet ImageNet1K_V1) | Tự chuyển sang `[-1.0, 1.0]` |
| `DISTS` | Thấp hơn (↓) | `DISTS_pytorch.DISTS()` (VGG16 ImageNet1K_V1) | `[0.0, 1.0]` |

Cách gọi trong Python (hoặc dùng trực tiếp `scripts/eval_restored_iqa.py --metadata-csv <path>`):
```python
import sys
sys.path.insert(0, "tv2_iqa_restoration")
from src.image_io import load_rgb_float
from src.iqa import IQAEvaluator

evaluator = IQAEvaluator(device="auto", lpips_net="alex", ssim_win_size=11)
scores = evaluator.compute(load_rgb_float(clean_path), load_rgb_float(restored_path))
# scores -> {'psnr': ..., 'ssim': ..., 'lpips': ..., 'dists': ...}
```

---

## 3. Thông tin 2 Mô hình Restoration Baselines (Thí nghiệm E3)

### Baseline 1: `nafnet_w32_multideg` (In-domain Multi-Degradation Fine-tuned CNN — *Blind*)
* **Kiến trúc:** `NAFNet` (Chen et al., ECCV 2022) — `src/restoration/nafnet_arch.py` (`width=32`, `enc_blk_nums=[1, 1, 1, 28]`, `middle_blk_num=1`, `dec_blk_nums=[1, 1, 1, 1]`, `pad_multiple=16`).
* **Huấn luyện:** 15 epochs trên tập `train` của TV1 (6,000 cặp bao phủ cả 3 loại suy giảm × 4 severity), validate trên `val`, loss Charbonnier, patch `128×128`, batch size 8, AdamW (`lr=2e-4` → `1e-6`), AMP FP16, `seed=2024`.
* **Checkpoint bàn giao cho TV3:** `checkpoints/nafnet_w32_multideg/best.pth` (`val_psnr = 28.292 dB`, log huấn luyện tại `outputs/restoration/nafnet_train_log.csv`).
  * *Gợi ý cho TV3:* Có thể dùng trực tiếp `NAFNet` + khởi tạo từ `best.pth` (hoặc train cùng kiến trúc) khi gắn thêm Perceptual Loss + Frozen YOLO Detection Loss + GradNorm để phép so sánh E3 vs E4 vs E5 công bằng tuyệt đối về mặt backbone.
* **Tốc độ suy luận (GTX 1060 6GB):** Trung bình `145.9 ms/ảnh` trên tập `test` (6,000 ảnh).

### Baseline 2: `restormer_fbcnn_pretrained` (Off-the-shelf Pretrained — *Oracle-routed*)
* **Cơ chế:** Không fine-tune trên VOC2007; định tuyến đến checkpoint pretrained chính thức theo loại degradation đã biết (`src/restoration/pretrained_router.py`):
  * `gaussian_noise` → **Restormer** (`pretrained/gaussian_color_denoising_blind.pth`, Zamir et al. CVPR 2022, huấn luyện trên AWGN $\sigma \in [0, 50]$, `LayerNorm_type='BiasFree'`).
  * `gaussian_blur` → **Restormer** (`pretrained/single_image_defocus_deblurring.pth`, huấn luyện trên tập DPDD single-image defocus blur, `LayerNorm_type='WithBias'`).
  * `jpeg_compression` → **FBCNN** (`pretrained/fbcnn_color.pth`, Jiang et al. ICCV 2021, blind JPEG artifact removal tự dự đoán Quality Factor).
* **Lưu ý công bằng khi báo cáo:** Baseline 2 biết trước loại suy giảm để chọn checkpoint (*oracle routing*), trong khi Baseline 1 (`nafnet_w32_multideg`) dùng duy nhất 1 mạng cho mọi ảnh (*blind*).
* **Tốc độ suy luận (GTX 1060 6GB, FP32 nguyên ảnh, 0 tiled fallbacks):**
  * `Restormer` (`gaussian_noise`): `1,710.8 ms/ảnh`
  * `Restormer` (`gaussian_blur`): `1,445.5 ms/ảnh`
  * `FBCNN` (`jpeg_compression`): `290.3 ms/ảnh` (QF dự đoán trung bình: `39.95, 19.90, 9.91, 7.82` ứng với Q thật `40, 20, 10, 5`).

---

## 4. Danh mục File Kết quả bàn giao cho TV4 (Tập `test` = 6,000 biến thể / 500 ảnh gốc)

Tất cả đường dẫn dưới đây nằm trong `tv2_iqa_restoration/`:

1. **Ảnh khôi phục (PNG lossless, giữ nguyên `image_id` và kích thước `(H, W)` gốc):**
   * `outputs/restored/nafnet_w32_multideg/<degradation>/severity_<1-4>/voc2007/test/<image_id>.png`
   * `outputs/restored/restormer_fbcnn_pretrained/<degradation>/severity_<1-4>/voc2007/test/<image_id>.png`
2. **Metadata khôi phục (chuẩn mục 7.2 — có `variant_id`, `restored_path`, `checkpoint_id`, `seed`, `infer_ms`):**
   * `outputs/restoration/nafnet_w32_multideg_metadata.csv`
   * `outputs/restoration/restormer_fbcnn_pretrained_metadata.csv`
3. **Bảng điểm IQA (per-image 6,000 dòng & summary 12 dòng theo `degradation × severity`):**
   * **E2 — Degraded:** `outputs/iqa/degraded_iqa_per_image.csv`, `outputs/iqa/degraded_iqa_summary.csv`
   * **E3 — Baseline 1 (NAFNet-FT):** `outputs/iqa/nafnet_w32_multideg_iqa_per_image.csv`, `outputs/iqa/nafnet_w32_multideg_iqa_summary.csv`
   * **E3 — Baseline 2 (Restormer+FBCNN):** `outputs/iqa/restormer_fbcnn_pretrained_iqa_per_image.csv`, `outputs/iqa/restormer_fbcnn_pretrained_iqa_summary.csv`
4. **Bảng đối chiếu tổng hợp & Hình minh họa cho báo cáo:**
   * `outputs/iqa/iqa_comparison_test.csv`
   * `outputs/figures/iqa_curves_by_severity.png`
   * `outputs/figures/visual_examples_grid.png`

---

## 5. Phiên bản môi trường thực nghiệm
* OS / GPU: Windows 10/11 · NVIDIA GeForce GTX 1060 6GB (Driver 560.94, CUDA 12.6)
* Python `3.13.4` · `torch==2.6.0+cu124` · `torchvision==0.21.0+cu124`
* `lpips==0.1.4` · `DISTS-pytorch==0.1` · `scikit-image==0.26.0` · `pillow==13.0.0` · `opencv-python==5.1.0.95` · `numpy==2.5.4` · `pandas==3.1.2`
