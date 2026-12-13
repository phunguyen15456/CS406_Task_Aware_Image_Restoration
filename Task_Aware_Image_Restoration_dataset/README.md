# Task-Aware Image Restoration — Dataset & Image Degradation (TV1)

Tạo lúc: 2026-12-09T08:53:51 · Seed: 2024 · Kết quả validation: PASS=34 (chi tiết: `reports/validation_report.csv`)

## 1. Giới thiệu đề tài
Nghiên cứu mối quan hệ giữa chất lượng ảnh theo cảm nhận và chất lượng ảnh đối với thị giác máy tính (Object Detection). Dataset này cung cấp ảnh clean, ảnh bị suy giảm có kiểm soát (3 loại × 4 mức) và annotation nguyên bản để TV2 (IQA/Restoration), TV3 (Detection), TV4 (Evaluation) sử dụng.

## 2. Dataset sử dụng
PASCAL VOC2007 (trainval + annotated test, 9,963 ảnh, 20 class). Không dùng COCO.

## 3. Nguồn tải
VOC2007: https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/ (`VOCtrainval_06-Nov-2007.tar`, `VOCtest_06-Nov-2007.tar`; MD5 được kiểm tra khi tải).

## 4. Cấu trúc thư mục của gói bàn giao
```
processed_dataset/
  clean/voc2007/<split>/<image_id>.jpg                (bản sao nguyên byte của ảnh gốc)
  degraded/<degradation>/severity_<1-4>/voc2007/<split>/<image_id>.(png|jpg)
  annotations/voc2007/Annotations/<id>.xml            (XML nguyên bản)
  annotations/class_mapping/voc2007_classes.csv
  manifest.csv  metadata.csv  selected_manifest.csv  {train,val,test}_manifest.csv  voc2007_manifest.csv
configs/ (degradation_config.yaml, dataset_config.yaml)   scripts/degradation_lib.py   reports/   handover/
```
Đường dẫn trong `metadata.csv` là **tương đối so với thư mục `processed_dataset/`**. Riêng `manifest.csv` / `selected_manifest.csv`: `clean_path` và `annotation_path` trỏ tới dữ liệu thô gốc (tương đối so với `/content` trên Colab, vd `raw_data/VOCdevkit/...`); dữ liệu thô không nằm trong gói zip.

## 5. Class
VOC2007 (20 class, giữ nguyên tên trong XML): `aeroplane`, `bicycle`, `bird`, `boat`, `bottle`, `bus`, `car`, `cat`, `chair`, `cow`, `diningtable`, `dog`, `horse`, `motorbike`, `person`, `pottedplant`, `sheep`, `sofa`, `train`, `tvmonitor`

## 6. Quy tắc image_id
`voc2007_<tên ảnh gốc>` (vd `voc2007_000001`). `source_image_id` là tên ảnh gốc (vd `000001`).

## 7. Quy tắc variant_id
`<image_id>__clean` và `<image_id>__<degradation>_s<severity>` (vd `voc2007_000001__gaussian_noise_s2`). Mỗi ảnh gốc có 13 variant.

## 8. Quy tắc split
Chia theo ảnh gốc **trước** khi degradation; mọi variant kế thừa split của ảnh gốc. `train` = official train, `val` = official val, `test` = official test (annotated) của VOC2007.

| dataset | split | n_images | n_with_objects | n_objects | n_selected_for_degradation |
|---|---|---|---|---|---|
| voc2007 | test | 4952 | 4952 | 14976 | 500 |
| voc2007 | train | 2501 | 2501 | 7844 | 500 |
| voc2007 | val | 2510 | 2510 | 7818 | 250 |

## 9. Phương pháp degradation
Tất cả variant sinh **trực tiếp từ ảnh clean**, không chồng degradation lên nhau. Ảnh được đọc thành RGB uint8 (ảnh xám được chuyển thành RGB 3 kênh; không áp dụng EXIF transpose để tọa độ bbox đúng với pixel gốc).
- Gaussian Noise: `I + N(0, sigma^2)`, clip [0,255], lưu PNG. Seed cho mỗi ảnh/mức = `sha256(seed|image_id|degradation|severity)[:4]`.
- Gaussian Blur: `cv2.GaussianBlur`, kernel vuông lẻ `k = 2*ceil(3*sigma)+1`, viền `BORDER_REFLECT_101`, lưu PNG, không resize/crop.
- JPEG Compression: Pillow, chroma subsampling 4:2:0, `optimize=False`, `progressive=False`, lưu JPEG.

## 10. Tham số severity
Mức degradation được chọn đủ mạnh để nhận biết bằng mắt thường.

| Severity | Gaussian noise (sigma) | Gaussian blur (sigma) | JPEG (quality) |
|---|---|---|---|
| 1 | 15 | 1.5 | 40 |
| 2 | 25 | 3.0 | 20 |
| 3 | 40 | 4.5 | 10 |
| 4 | 60 | 6.0 | 5 |

## 11. Quy tắc annotation
Degradation không đổi hình học nên bbox, nhãn và số object giữ nguyên; mọi variant dùng XML của ảnh gốc (giữ cả trường `difficult`).

## 12. Cấu trúc metadata.csv
Một dòng = một variant. Cột: `image_id, variant_id, dataset, source_image_id, original_filename, degradation, severity, parameter_value, split, official_split, clean_path, degraded_path, annotation_path, annotation_format, width, height, seed`. Với `clean`: `degradation=clean`, `severity=0`, `degraded_path` = `clean_path`. `seed` chỉ có ở gaussian_noise. Hãy đọc CSV với `dtype=str` để không mất số 0 đầu của `source_image_id`.

Số variant:

| dataset | clean | gaussian_blur | gaussian_noise | jpeg_compression |
|---|---|---|---|---|
| voc2007 | 1250 | 5000 | 5000 | 5000 |

## 13. Cách tái tạo dataset
Chạy lại notebook theo thứ tự các phần (cùng `SEED`, cùng `SUBSET`, cùng phiên bản thư viện trong `configs/degradation_config.yaml`). Tập con ảnh gốc được chọn bằng `random_state=SEED` trên danh sách sắp xếp theo `image_id` nên chọn lại sẽ giống hệt.

## 14. Cách chạy validation
Chạy Phần 7 của notebook. Kết quả ở `reports/validation_report.csv` (PASS / FAIL / WARNING).

## 15. Lỗi và hạn chế
- Chỉ degradation một **tập con** ảnh gốc (xem `selected_manifest.csv`, cấu hình `SUBSET` trong `configs/dataset_config.yaml`): voc2007: 1250 ảnh gốc. Lý do: dung lượng (12 biến thể mỗi ảnh).
- Chỉ chọn ảnh có ít nhất 1 object (`REQUIRE_ANNOTATION_FOR_SUBSET`).
- Ảnh xám được chuyển sang RGB trong ảnh degraded (ảnh clean giữ nguyên bản gốc).
- JPEG tái lập từng pixel chỉ đảm bảo khi cùng phiên bản Pillow/libjpeg.
- Mức degradation khá mạnh (đặc biệt blur σ=6 và JPEG quality=5): độ chính xác detection giảm rõ là điều được kỳ vọng.
- Human Evaluation (MOS) **chưa được triển khai**; không có dữ liệu MOS.

## 16. Hướng dẫn sử dụng
```python
import pandas as pd
from PIL import Image
ROOT = "processed_dataset"
md = pd.read_csv(f"{ROOT}/metadata.csv", dtype=str)
iid = "voc2007_000001"                      # đổi thành một image_id có trong metadata
rows = md[md.image_id == iid].set_index("variant_id")
clean = Image.open(f"{ROOT}/{rows.loc[iid + '__clean', 'degraded_path']}")
noise1 = Image.open(f"{ROOT}/{rows.loc[iid + '__gaussian_noise_s1', 'degraded_path']}")
blur4 = Image.open(f"{ROOT}/{rows.loc[iid + '__gaussian_blur_s4', 'degraded_path']}")
jpeg2 = Image.open(f"{ROOT}/{rows.loc[iid + '__jpeg_compression_s2', 'degraded_path']}")
ann_path = rows.iloc[0]["annotation_path"]   # file .xml của ảnh gốc
```

## Bàn giao
TV2: `handover/TV2_clean_degraded_pairs.csv` · TV3: `handover/TV3_detection_index.csv` + `annotations/` · TV4: `metadata.csv`, `manifest.csv`, `reports/validation_report.csv`. Chi tiết: `handover/HANDOVER.md`.
