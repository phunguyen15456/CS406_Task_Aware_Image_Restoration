# CS406 — Task-Aware Image Restoration

Nghiên cứu mối quan hệ giữa chất lượng ảnh theo cảm nhận (IQA) và hiệu suất thị giác máy tính (Object Detection trên PASCAL VOC2007).

---

## Cấu trúc Repository

* [`Task_Aware_Image_Restoration_dataset/`](./Task_Aware_Image_Restoration_dataset/) — **TV1 (Dataset & Degradation):** Cấu hình tạo suy giảm (Gaussian Noise, Gaussian Blur, JPEG Compression × 4 mức severity), manifest, metadata, báo cáo kiểm định và file bàn giao CSV (`handover/`). *(Ảnh gốc và ảnh suy giảm dung lượng lớn không đẩy vào nhánh code).*
* [`tv2_iqa_restoration/`](./tv2_iqa_restoration/) — **TV2 (IQA & Image Restoration Baselines — Mốc M2):**
  * Tài liệu bàn giao cho TV3 & TV4: [`tv2_iqa_restoration/HANDOVER_TV2.md`](./tv2_iqa_restoration/HANDOVER_TV2.md)
  * Hướng dẫn cài đặt & tái lập thực nghiệm: [`tv2_iqa_restoration/README.md`](./tv2_iqa_restoration/README.md)
  * Bảng kết quả IQA tổng hợp (E2 & E3): [`tv2_iqa_restoration/outputs/iqa/iqa_comparison_test.csv`](./tv2_iqa_restoration/outputs/iqa/iqa_comparison_test.csv)
  * Biểu đồ & lưới ảnh trực quan: [`tv2_iqa_restoration/outputs/figures/`](./tv2_iqa_restoration/outputs/figures/)

---

## Checkpoint & Ảnh Restored

* **Toàn bộ Checkpoint đã có sẵn trực tiếp trong repo** (cần cài `git-lfs` khi clone để kéo đủ `fbcnn_color.pth`):
  * **NAFNet-FT (Baseline 1 — cho TV3):** `tv2_iqa_restoration/checkpoints/nafnet_w32_multideg/best.pth` (`65.5 MB`)
  * **Restormer + FBCNN (Baseline 2):** `tv2_iqa_restoration/pretrained/` (`gaussian_color_denoising_blind.pth`, `single_image_defocus_deblurring.pth`, `fbcnn_color.pth`)

* **12,000 ảnh test đã khôi phục (~2.7 GB)** được đính kèm tại mục **[GitHub Releases](https://github.com/phunguyen15456/CS406_Task_Aware_Image_Restoration/releases)** của repository:
  1. **`restored_nafnet_w32_multideg_test.zip` (~1.50 GB)** — giải nén vào `tv2_iqa_restoration/outputs/restored/nafnet_w32_multideg/`
  2. **`restored_restormer_fbcnn_pretrained_test.zip` (~1.17 GB)** — giải nén vào `tv2_iqa_restoration/outputs/restored/restormer_fbcnn_pretrained/`
