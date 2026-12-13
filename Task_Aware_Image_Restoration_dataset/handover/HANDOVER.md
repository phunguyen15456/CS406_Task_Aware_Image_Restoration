# Bàn giao TV1

## TV2 (IQA & Restoration baselines)
- `TV2_clean_degraded_pairs.csv`: mỗi dòng là một cặp (ảnh clean, ảnh degraded) kèm degradation/severity/tham số. Đường dẫn tương đối so với `processed_dataset/`.
- Tính PSNR/SSIM/LPIPS/DISTS giữa `clean_path` và `degraded_path`.

## TV3 (Object Detection, Task-aware Restoration)
- `TV3_detection_index.csv`: mỗi variant kèm `annotation_path`, `annotation_format`, `source_image_id`, split.
- Annotation: `processed_dataset/annotations/` (VOC XML nguyên bản). Class mapping ở `annotations/class_mapping/voc2007_classes.csv`.

## TV4 (Evaluation & Statistics)
- `processed_dataset/metadata.csv`, `processed_dataset/manifest.csv`, `reports/validation_report.csv`.
- Phân tích được theo dataset / degradation / severity / split.
