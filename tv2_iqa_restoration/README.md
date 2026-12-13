# TV2 — IQA & Image Restoration Baselines

Tài liệu bàn giao chi tiết cho TV3 và TV4 xem tại [`HANDOVER_TV2.md`](./HANDOVER_TV2.md).

## 1. Cài đặt môi trường (Windows + GTX 1060 6GB, CUDA 12.4)

```powershell
# 1. Tạo virtual environment bằng Python 3.13
py -3.13 -m venv tv2_iqa_restoration\.venv

# 2. Cài PyTorch + torchvision hỗ trợ CUDA 12.4 (tương thích GTX 1060 sm_61)
tv2_iqa_restoration\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Cài các thư viện IQA, xử lý ảnh và vẽ biểu đồ
tv2_iqa_restoration\.venv\Scripts\python.exe -m pip install -r tv2_iqa_restoration\requirements.txt
```

## 2. Giai đoạn 1 & 2 — Kiểm thử và chạy Benchmark IQA (E2: Degraded)

```powershell
# Kiểm thử Sanity Check (Clean vs Clean & tính đơn điệu theo severity 1->4)
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\test_iqa_sanity.py

# Tính PSNR, SSIM, LPIPS, DISTS cho tập test (6,000 cặp, hỗ trợ --resume)
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\run_iqa_benchmark.py --splits test --resume
```

## 3. Giai đoạn 3 — Restoration Baselines (E3)

### Baseline 1: Fine-tune NAFNet-width32 đa suy giảm (`nafnet_w32_multideg`)
```powershell
# 1. Huấn luyện 15 epochs trên tập train/val (lưu best.pth và last.pth)
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\train_nafnet.py

# 2. Khôi phục 6,000 ảnh tập test (giữ nguyên kích thước gốc & image_id)
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\run_restoration.py --splits test --resume

# 3. Đánh giá IQA cho ảnh đã khôi phục
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\eval_restored_iqa.py --metadata-csv tv2_iqa_restoration\outputs\restoration\nafnet_w32_multideg_metadata.csv --resume
```

### Baseline 2: Pretrained Restormer + FBCNN (`restormer_fbcnn_pretrained`)
Tải tự động 3 trọng số pretrained chính thức vào `tv2_iqa_restoration/pretrained/`:
```powershell
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\download_pretrained.py
```
Sau đó chạy khôi phục và đánh giá IQA:
```powershell
# 1. Khôi phục 6,000 ảnh tập test (hỗ trợ --max-per-group 3 để test nhanh)
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\run_restoration_b2.py --splits test --resume

# 2. Đánh giá IQA cho ảnh đã khôi phục
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\eval_restored_iqa.py --metadata-csv tv2_iqa_restoration\outputs\restoration\restormer_fbcnn_pretrained_metadata.csv --resume
```

## 4. Giai đoạn 4 — Xuất bảng đối chiếu & Biểu đồ tổng hợp (Mốc M2)

```powershell
tv2_iqa_restoration\.venv\Scripts\python.exe tv2_iqa_restoration\scripts\generate_tv2_report.py
```
Kết quả sinh ra tại:
* `tv2_iqa_restoration/outputs/iqa/iqa_comparison_test.csv`
* `tv2_iqa_restoration/outputs/figures/iqa_curves_by_severity.png`
* `tv2_iqa_restoration/outputs/figures/visual_examples_grid.png`
