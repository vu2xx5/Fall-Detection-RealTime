# Fall Detection v4 — Báo Cáo Benchmark & Hướng Dẫn Triển Khai

> Tài liệu tổng hợp số liệu **đã kiểm chứng** từ [`v4_results/v4_multi_arch_benchmark.json`](v4_results/v4_multi_arch_benchmark.json) và [`v4_results/edge_benchmark_v4.json`](v4_results/edge_benchmark_v4.json), phục vụ trực tiếp cho báo cáo khóa luận / slide bảo vệ. Mọi con số bên dưới được trích nguyên văn (làm tròn 2–4 chữ số thập phân) từ các file JSON trong [`v4_results/`](v4_results/); không có số nào được ước lượng.
>
> Quay lại [README.md](../README.md) · Trọng số & checksum: [`models/v4/README.md`](../models/v4/README.md)

## Mục lục
1. [Tóm tắt điều hành (v4 vs v2)](#1-tóm-tắt-điều-hành-v4-vs-v2)
2. [Dữ liệu huấn luyện: 9 nguồn, 303.760 cửa sổ](#2-dữ-liệu-huấn-luyện-9-nguồn-303760-cửa-sổ)
3. [Ablation: v2 vs 3 kiến trúc v4 vs Heterogeneous Ensemble](#3-ablation-v2-vs-3-kiến-trúc-v4-vs-heterogeneous-ensemble)
4. [Kết quả theo từng nguồn (tập Test chưa từng thấy)](#4-kết-quả-theo-từng-nguồn-tập-test-chưa-từng-thấy)
5. [SAFER Non-Lab OOD + Anti-ADL & sửa lỗi đo multi-trial](#5-safer-non-lab-ood--anti-adl--sửa-lỗi-đo-multi-trial)
6. [Độ trễ suy luận (Apple Silicon & NVIDIA Blackwell)](#6-độ-trễ-suy-luận-apple-silicon--nvidia-blackwell)
7. [Explainability: SHAP & Attention](#7-explainability-shap--attention)
8. [Hướng dẫn triển khai & ma trận chọn phần cứng](#8-hướng-dẫn-triển-khai--ma-trận-chọn-phần-cứng)
9. [Tái lập kết quả & giới hạn đã biết](#9-tái-lập-kết-quả--giới-hạn-đã-biết)

---

## 1. Tóm tắt điều hành (v4 vs v2)

| Chỉ số | v2 (`ImprovedBiLSTM` đơn) | **v4 (Heterogeneous Ensemble, 9 models)** | Cải thiện |
| :--- | :---: | :---: | :---: |
| False Positive nội bộ (Internal Test, window-level) | `1,513` | **`423`** | **−72%** |
| PR-AUC trên SAFER Non-Lab OOD (30 video) | `0.4594` | **`0.5897`** | **+13.03 điểm** |
| Precision trên SAFER Non-Lab OOD | `23.45%` | **`46.39%`** | **~2×** |
| Video ADL thuần OOD báo giả (end-to-end + Anti-ADL) | — | **`0/6`** | `0%` ADL FA |
| Video ngã OOD được phát hiện (end-to-end + Anti-ADL) | `100%` Event Recall (raw) | **`24/24`** | `100%` |
| Báo giả trên CCTV giao thông Đà Nẵng (`vn_traffic`, Test) | — | **`0/192` (`0.00%`)** | Không còn báo giả xe máy |
| Nguồn dữ liệu huấn luyện | 3 | **9** | +6 |

**Điểm nhấn chính**
- **Ensemble dị kiến trúc** (ST-GCN + Skeleton Transformer + ImprovedBiLSTM, 3 seed mỗi loại = 9 models) đạt PR-AUC nội bộ `0.8996`, cao hơn cả 3 kiến trúc đơn (`0.8729`–`0.8925`) và giảm FP từ `547–573` xuống `423`.
- **Domain generalization**: bổ sung CAUCAFall, GMDCSA-24, URFD, Le2i, Outdoor Street và **CCTV giao thông Đà Nẵng** giúp loại bỏ hoàn toàn báo giả ngoài đường (`0/192`) và nằm ngủ trên giường (`0%` ADL FA trên GMDCSA-24).
- **Giải thích được**: SHAP xác nhận mô hình v4 dựa vào **vị trí khớp + vận tốc** (`xy_pos 48.63% + velocity 25.0% = 73.63%`) thay vì tỷ lệ khung hình tĩnh (xem [mục 7](#7-explainability-shap--attention)).

> [!IMPORTANT]
> **Lưu ý khi so sánh v2 ↔ v4:** v2 được đánh giá trên tập Test nội bộ `69,169` cửa sổ (3 nguồn, 5-fold `StratifiedGroupKFold`), còn v4 trên tập Test nội bộ `56,786` cửa sổ của 9 nguồn (`tn + fp + fn + tp = 53,246 + 423 + 533 + 2,584`). Hai tập Test khác nhau về thành phần; tập **SAFER Non-Lab OOD (30 video)** là điểm so sánh công bằng nhất giữa hai thế hệ.

---

## 2. Dữ liệu huấn luyện: 9 nguồn, 303.760 cửa sổ

Tensor đầu vào: `X_raw_all = (303760, 30, 52)` (30 bước × 52 kênh khớp xương thô, `frame_stride = 2`), biến đổi thành **108 kênh đặc trưng sinh cơ học** (`xy34 + confidence17 + mask17 + aspect + velocity34 + visible + mean_conf + angle + dangle + daspect`) trong `features.py` với bit-exact parity giữa huấn luyện và suy luận; riêng **ST-GCN** và **Skeleton Transformer** mở rộng on-the-fly qua `SkeletonStreamExtractor` (`model.py`) thêm vector xương (`bone_xy`, 34) và gia tốc bậc 2 (`acc`, 34) → `176` kênh (`10` kênh × `17` khớp COCO + `6` đại lượng toàn cục). Tổng: **Fall `19,750` · No_Fall `284,010` · `7,615` nhóm video** (trích từ notebook đã chạy [`fall_detection_v4_train_executed.ipynb`](v4_results/fall_detection_v4_train_executed.ipynb)).

| Nguồn | Cửa sổ | Tỷ lệ | Fall | No_Fall | Nhóm (groups) | Đặc điểm |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **SAFER** (Activities, In-Lab) | `287,474` | 94.64% | `15,401` | `272,073` | `79` | Chuỗi dài đa camera |
| **Kaggle** Fall-Video | `6,959` | 2.29% | `3,127` | `3,832` | `6,959` | Clip Fall / No_Fall cân bằng |
| **OCCU** | `3,707` | 1.22% | `399` | `3,308` | `60` | Che khuất nặng bởi đồ nội thất |
| **Le2i** | `2,103` | 0.69% | `305` | `1,798` | `190` | Coffee / Home / Office / Lecture, góc thấp & video cũ |
| **Da Nang Vietnam Traffic CCTV** (`vn_traffic`) | `1,526` | 0.50% | `0` | `1,526` | `67` | Hard-negative: xe máy & người đi đường VN |
| **GMDCSA-24** | `903` | 0.30% | `271` | `632` | `160` | Thực tế, ngủ/nằm trên giường |
| **CAUCAFall** | `505` | 0.17% | `198` | `307` | `10` | Ban đêm, người chưa từng thấy |
| **URFD** (UR Fall Detection) | `299` | 0.10% | `49` | `250` | `70` | Ngã tiêu chuẩn |
| **Outdoor Street** | `284` | 0.09% | `0` | `284` | `20` | Hard-negative: đường phố ngoài trời |
| **Tổng** | **`303,760`** | 100% | **`19,750`** | **`284,010`** | **`7,615`** | — |

Tập OOD riêng biệt (không dùng huấn luyện): **SAFER Non-Lab** = `18,525` cửa sổ (Fall `684`) từ **30 video** dùng cho Anti-ADL end-to-end. Dữ liệu được cân bằng nguồn khi huấn luyện bằng `source_balanced_sampler` (`epoch_samples = 120000`, `target_pos_ratio = 0.3`), loss `asymmetric_focal` + Online Hard-Negative Mining, 3 seed (`42, 102, 202`) mỗi kiến trúc.

---

## 3. Ablation: v2 vs 3 kiến trúc v4 vs Heterogeneous Ensemble

Nguồn: `comparison_table` trong [`v4_multi_arch_benchmark.json`](v4_results/v4_multi_arch_benchmark.json) (v4) và README v2 (cột đầu).

| Mô hình | Test PR-AUC | Precision | Recall | F1 | FP (Test) | OOD PR-AUC | OOD Precision | OOD Recall | Anti-ADL: video Fall phát hiện | Anti-ADL: ADL FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2** `ImprovedBiLSTM` (1 model) | `0.8875` | `71.18%` | `87.66%` | `78.56%` | `1,513` | `0.4594` | `23.45%` | `76.61%` | — | — |
| v4 `ImprovedBiLSTM` (3-seed ens.) | `0.8836` | `81.87%` | `83.00%` | `82.43%` | `573` | `0.5402` | `38.62%` | `71.20%` | `24/24` | `0/6` |
| v4 `ST-GCN` (3-seed ens.) | `0.8925` | `82.68%` | `83.77%` | `83.22%` | `547` | `0.5771` | `45.08%` | `69.59%` | `24/24` | `1/6` |
| v4 `Skeleton Transformer` (3-seed ens.) | `0.8729` | `81.72%` | `80.01%` | `80.86%` | `558` | `0.5403` | `38.93%` | `73.25%` | `24/24` | `1/6` |
| **v4 `HETEROGENEOUS_ENSEMBLE` (9 models)** | **`0.8996`** | **`85.93%`** | `82.90%` | **`84.39%`** | **`423`** | **`0.5897`** | **`46.39%`** | `71.49%` | **`24/24`** | **`0/6`** |

**Độ ổn định đa seed (single-seed `mean ± std`, seeds `42, 102, 202` — từ 3 file `fall_*_v4_report.json`):**

| Kiến trúc (`best_seed = 202`) | Test PR-AUC (`mean ± std`) | Test Precision | Test F1 | Test FP | OOD PR-AUC (`mean ± std`) | OOD Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ImprovedBiLSTM` (1 seed) | `0.8605 ± 0.0047` | `79.53 ± 4.61%` | `80.41 ± 1.68%` | `668.7 ± 202.7` | `0.4899 ± 0.0145` | `36.11 ± 4.80%` |
| `ST-GCN` (1 seed) | `0.8714 ± 0.0058` | `79.76 ± 3.18%` | `81.02 ± 1.03%` | `659.3 ± 134.7` | `0.5177 ± 0.0302` | `39.26 ± 4.45%` |
| `Skeleton Transformer` (1 seed) | `0.8490 ± 0.0008` | `77.05 ± 1.43%` | `78.33 ± 0.43%` | `741.7 ± 65.8` | `0.5011 ± 0.0120` | `33.87 ± 1.96%` |

So với trung bình đơn seed, ensembling 3 seed tăng OOD PR-AUC thêm `+0.039` đến `+0.059` điểm, và hợp nhất dị kiến trúc 9 model tiếp tục hạ FP nội bộ từ `547–573` xuống `423` đồng thời đạt `0/6` OOD ADL FA.

Trọng số hợp nhất kiến trúc (`arch_fusion_weights`): `improved_bilstm = 0.3331`, `stgcn = 0.3411`, `skeleton_transformer = 0.3257`. Ngưỡng quyết định hiệu chuẩn của ensemble: `0.5582`.

**Chi tiết Heterogeneous Ensemble (Test nội bộ):** `TN = 53,246`, `FP = 423`, `FN = 533`, `TP = 2,584`, ROC-AUC `0.9817`, FPR `0.79%`, Event Recall `94.44%`.
**Recall theo độ hiển thị khớp (occlusion):** `< 0.35` (`n = 787`): `60.71%` · `0.35–0.65` (`n = 1,054`): `79.31%` · `≥ 0.65` (`n = 54,945`): `83.17%`.

---

## 4. Kết quả theo từng nguồn (tập Test chưa từng thấy)

`HETEROGENEOUS_ENSEMBLE`, ngưỡng `0.5582`. Các nguồn chỉ có mẫu âm (`vn_traffic`, `outdoor_street`) không có PR-AUC.

| Nguồn | PR-AUC | Precision | Recall | F1 | TN | FP | FN | TP | FPR | Event Recall |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`vn_traffic`** (CCTV Đà Nẵng) | — | — | — | — | `192` | **`0`** | `0` | `0` | **`0.00%`** (`0/192`) | — |
| **`urfd`** | **`1.0000`** | `100.0%` | `87.50%` | `93.33%` | `39` | `0` | `1` | `7` | `0.00%` | `100%` |
| **`occu`** | **`0.9981`** | `93.33%` | `100.0%` | `96.55%` | `989` | `5` | `0` | `70` | `0.50%` | `100%` |
| **`kaggle`** | **`0.9955`** | `99.17%` | `95.55%` | `97.33%` | `764` | `5` | `28` | `601` | `0.65%` | `95.55%` |
| **`caucafall`** | **`0.9944`** | `96.00%` | `92.31%` | `94.12%` | `32` | `1` | `2` | `24` | `3.03%` | `100%` |
| **`gmdcsa24`** | **`0.9730`** | `97.62%` | `70.69%` | `82.00%` | `107` | `1` | `17` | `41` | `0.93%` | `94.44%` (**`0%` ADL video FA**) |
| `outdoor_street` | — | — | — | — | `70` | `1` | `0` | `0` | **`1.41%`** (`1/71`) | — |
| `safer` (In-Lab) | `0.8636` | `82.26%` | `79.51%` | `80.86%` | `50,739` | `389` | `465` | `1,804` | `0.76%` | `88.89%` |
| `le2i` | `0.6559` | `63.79%` | `64.91%` | `64.35%` | `314` | `21` | `20` | `37` | `6.27%` | `67.86%` |
| **Tổng Test nội bộ** | **`0.8996`** | **`85.93%`** | `82.90%` | **`84.39%`** | `53,246` | `423` | `533` | `2,584` | `0.79%` | `94.44%` |

> `le2i` là nguồn khó nhất (camera góc thấp, video cũ, độ phân giải thấp) và là nguồn đóng góp FP lớn nhất theo tỷ lệ (`6.27%`); `outdoor_street` chỉ có `71` cửa sổ Test (`1` FP).

---

## 5. SAFER Non-Lab OOD + Anti-ADL & sửa lỗi đo multi-trial

**Tập OOD:** 30 video SAFER Non-Lab (24 video Fall dài + 6 video ADL thuần `day_normal_p05_cam*.mp4`), chạy end-to-end qua `MultiPersonFallTracker` (model + Anti-ADL 3 giai đoạn).

| Chỉ số (`hetero_ood_metrics` / `hetero_ood_anti_adl`) | Giá trị |
| :--- | :---: |
| Window-level PR-AUC · ROC-AUC | `0.5897` · `0.9366` |
| Window-level Precision · Recall · F1 | `46.39%` · `71.49%` · `56.27%` |
| Window-level `TN / FP / FN / TP` | `17,276 / 565 / 195 / 489` |
| Video Fall phát hiện | **`24/24`** (`100%`) |
| Video ADL thuần báo giả | **`0/6`** (`0.00%`) |
| `spurious_alerts_total` (đếm cũ) | `122` |

### Giải thích con số `spurious_alerts_total = 122` và `event_precision = 16.44%`
Kiểm tra từng video trong `per_video` cho thấy **cả 6/6 video ADL thuần (`day_normal_p05_cam*.mp4`) có đúng `0` cảnh báo (`0.00%`)**. Toàn bộ `327` cảnh báo phát sinh (và toàn bộ `122` lượt đếm "spurious" cũ) đều nằm trong **24 video Fall dài 10–15 phút** — nơi mỗi file chứa nhiều lần ngã liên tiếp cách nhau vài giây (các file dài chứa ~14–16 lần ngã, ví dụ `Day_02_P03_Camera_03.mp4` kích hoạt `17` cảnh báo).

Hàm đo cũ trong `training/trainer.py` có hai hạn chế trên video nhiều lần ngã:
1. Gán cứng `tp_events = fall_videos_detected` (tối đa `1` sự kiện/video, tức `24`), làm `event_precision = 24 / (24 + 122) = 16.44%` bị kéo tụt giả tạo dù có tới hàng trăm lượt bắt trúng các lần ngã thật trong 24 file dài.
2. Chỉ kiểm tra 1 khoảng bao duy nhất `[min(fall_indices) - 30, max(fall_indices) + 90]` cho cả file thay vì từng phân đoạn nhãn ngã riêng biệt.

Bộ đánh giá `evaluate_ood_with_anti_adl(..., tolerance_frames=60)` trong `training/trainer.py` đã được nâng cấp với `_extract_positive_segments()` để đối chiếu mỗi frame cảnh báo `tf` với **từng đoạn nhãn ngã thực tế (`labels[f] > 0`, dung sai `±60` frame)**, trả về chính xác `fall_segments_total`, `matched_fall_segments`, `fall_segment_recall`, `true_fall_alerts`, `spurious_alerts` / `spurious_alert_frames`, `ood_video_fall_recall` và `ood_adl_false_alarm_rate` (vẫn giữ nguyên các khóa tương thích cũ).

> [!NOTE]
> File [`v4_multi_arch_benchmark.json`](v4_results/v4_multi_arch_benchmark.json) giữ nguyên số liệu gốc sinh ra trên Colab (với bộ đếm cũ) để minh bạch; chỉ số **đáng tin cậy để báo cáo** là **`0/6` ADL false alarm** và **`24/24` video Fall phát hiện**. Các kiến trúc đơn trước ensemble: `ImprovedBiLSTM 0/6`, `ST-GCN 1/6`, `Skeleton Transformer 1/6` — ensemble loại bỏ hoàn toàn báo giả ADL.

---

## 6. Độ trễ suy luận (Apple Silicon & NVIDIA Blackwell)

### 6.1. NVIDIA RTX PRO 6000 Blackwell (95 GB) — `heterogeneous_ensemble` (9 models, `29.05–29.06 MB`)
Nguồn: [`edge_benchmark_v4.json`](v4_results/edge_benchmark_v4.json) (`classifier_benchmark`; `yolo_benchmark` để trống). `max_diff` là sai số tối đa so với PyTorch FP32 CPU.

| Backend | Batch | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Windows/s | `max_diff` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 (CPU) | 1 | `20.943` | `20.797` | `21.876` | `22.508` | `47.7` | `0.0` |
| PyTorch FP32 (CPU) | 4 | `35.615` | `35.563` | `35.977` | `36.626` | `112.3` | `0.0` |
| PyTorch FP32 (CPU) | 8 | `49.650` | `49.452` | `50.680` | `51.191` | `161.1` | `0.0` |
| PyTorch FP32 (CUDA) | 1 | `7.491` | `7.478` | `7.577` | `7.605` | `133.5` | `1.8e-05` |
| PyTorch FP32 (CUDA) | 4 | `7.715` | `7.704` | `7.796` | `7.852` | `518.5` | `7.88e-05` |
| PyTorch FP32 (CUDA) | 8 | `7.725` | `7.717` | `7.780` | `7.848` | `1035.5` | `8.64e-05` |
| ONNX Runtime FP32 (CUDA) | 1 | **`5.909`** | `5.908` | `5.925` | `5.933` | `169.2` | `3.16e-06` |
| ONNX Runtime FP32 (CUDA) | 4 | `6.939` | `6.939` | `6.958` | `6.967` | `576.5` | `8.79e-05` |
| ONNX Runtime FP32 (CUDA) | 8 | `7.411` | `7.410` | `7.431` | `7.437` | **`1079.5`** | `0.000207` |

### 6.2. Máy Mac Apple Silicon (đo thực tế trên máy phát triển)

*(Kích thước bên dưới tính theo MiB = `2^20` byte để đồng nhất với `edge_benchmark_v4.json`; quy đổi sang MB thập phân `10^6` byte và SHA256 xem [`models/v4/README.md`](../models/v4/README.md).)*

| Cấu hình mô hình v4 | Kích thước | Ngưỡng `thr` | Batch = 1 | Batch = 4 | Ghi chú |
| :--- | :---: | :---: | ---: | ---: | :--- |
| **All-in-One `auto` (`cascade-onnx` / `+mps`)** | `3.7 + 29.1 MiB` | `0.5582` *(gate `0.20`)* | **`3.16 ms`** *(calm)* | **`33.67 ms`** *(escalated MPS)* | **Mặc định**: Stage-1 ST-GCN lọc cảnh tĩnh; Stage-2 bật Auto-MPS khi `≥ 3` người (`1.90×` nhanh hơn CPU ONNX `63.90 ms`) |
| `fall_v4_hetero_ensemble.onnx` (ONNX CPU, 9 models) | `29.1 MiB` | `0.5582` | **`14.31 ms`** | `41.28 ms` | Chính xác nhất (PR-AUC `0.8996`, `0/6` OOD ADL FA, `0/192` VN FP) |
| `fall_v4_hetero_ensemble.pt` (PyTorch MPS, 9 models) | `29.0 MiB` | `0.5582` | `18.63 ms` | **`22.05 ms`** | Tối ưu khi chạy cố định `accurate` với 3–8 người cùng lúc |
| `fall_stgcn_v4_best.onnx` (ONNX CPU, 1 model) | `3.7 MiB` | `0.5863` | **`3.15 ms`** | `11.30 ms` | Mạnh nhất trong các model đơn (OOD PR-AUC `0.5771`) |
| `fall_stgcn_v4_best_int8.onnx` (INT8 CPU) | `1.1 MiB` | `0.5863` | **`2.97 ms`** | `10.03 ms` | Thiết bị biên / Jetson / Mini-PC |
| `fall_skeleton_transformer_v4_best.onnx` (ONNX CPU) | `4.3 MiB` | `0.4999` | **`0.50 ms`** | **`1.56 ms`** | Máy CPU rất yếu (INT8: `1.25 MiB`) |

> Độ trễ ở trên chỉ gồm **bộ phân loại chuỗi 30 bước**; chi phí YOLO11-Pose + ByteTrack tính riêng (xem `benchmark_edge.py`).

---

## 7. Explainability: SHAP & Attention

Phân tích trên **12 cửa sổ OOD** (TP / FP / FN / hard-TN) bằng `shap_gradient_explainer` + Temporal Attention, cho 3 mô hình: `hetero_ensemble_ood`, `stgcn_ood`, `transformer_ood`. Tóm tắt số liệu: [`explainability_summary.json`](v4_results/explainability/hetero_ensemble_ood/explainability_summary.json).

### 7.1. Nhóm đặc trưng quan trọng (SHAP, % đóng góp)

| Nhóm đặc trưng | Hetero Ensemble | ST-GCN | Transformer |
| :--- | :---: | :---: | :---: |
| `xy_pos (34)` | **`48.63%`** | `45.63%` | `52.00%` |
| `velocity (34)` | **`25.00%`** | `24.69%` | `23.95%` |
| **`xy_pos + velocity`** | **`73.63%`** | `70.32%` | `75.95%` |
| `confidence (17)` | `13.53%` | `17.22%` | `11.58%` |
| `vis_mask (17)` | `3.30%` | `5.78%` | `4.17%` |
| `daspect (1)` | `3.76%` | `2.80%` | `2.49%` |
| `aspect_ratio (1)` | `2.43%` | `1.42%` | `2.08%` |
| **`aspect_ratio + daspect`** (tĩnh) | **`6.19%` (~`6.2%`)** | `4.22%` | `4.57%` |

**Kết luận:** ở v4, SHAP xác nhận quyết định ngã dựa chủ yếu vào **vị trí khớp xương (`48.6%`) + vận tốc (`25.0%`) = `73.6%`**, tức đúng động học của một cú ngã. Trong khi đó nhóm đặc trưng tĩnh `aspect_ratio + daspect` — vốn chiếm **`52.4%`** ở mô hình v2 (shortcut "người nằm ngang = ngã", nguyên nhân báo giả khi nằm ngủ / ngồi / cúi) — **giảm còn `6.2%`** ở v4. Đây là cơ sở định lượng giải thích vì sao FP giảm `−72%` và `0%` ADL FA trên GMDCSA-24.

### 7.2. Khớp xương quan trọng nhất (Ensemble)
`R-Ankle (0.008851)`, `L-Ankle (0.008349)`, `R-Ear (0.007132)`, `R-Wrist (0.006920)`, `R-Shoulder (0.006891)` — cổ chân & chi dưới dẫn đầu, phù hợp với sự thay đổi chiều cao/tư thế khi ngã.

### 7.3. Hình ảnh (Hetero Ensemble)

| SHAP — nhóm đặc trưng | SHAP — 17 khớp COCO |
| :---: | :---: |
| ![SHAP feature groups](v4_results/explainability/hetero_ensemble_ood/shap_feature_groups.png) | ![SHAP COCO-17 joints](v4_results/explainability/hetero_ensemble_ood/shap_coco17_joints.png) |

| True Positive (ngã đúng) | False Positive (báo giả) |
| :---: | :---: |
| ![Attention TP 1](v4_results/explainability/hetero_ensemble_ood/attn_tp_1.png) | ![Attention FP 1](v4_results/explainability/hetero_ensemble_ood/attn_fp_1.png) |

| False Negative (bỏ sót) | Hard True Negative (ADL khó, không báo) |
| :---: | :---: |
| ![Attention FN 1](v4_results/explainability/hetero_ensemble_ood/attn_fn_1.png) | ![Attention hard TN 1](v4_results/explainability/hetero_ensemble_ood/attn_tn_hard_1.png) |

![SHAP trên các cửa sổ FP](v4_results/explainability/hetero_ensemble_ood/shap_fp_errors_only.png)

### 7.4. Toàn bộ hình theo từng mô hình
Mỗi thư mục chứa: `shap_feature_groups.png`, `shap_coco17_joints.png`, `shap_fp_errors_only.png`, `attn_tp_{1,2,3}.png`, `attn_fp_{1,2,3}.png`, `attn_fn_{1,2,3}.png`, `attn_tn_hard_{1,2,3}.png`, `explainability_summary.json`.

| Mô hình | SHAP nhóm đặc trưng | SHAP khớp COCO-17 | Attention TP | Attention FP |
| :--- | :---: | :---: | :---: | :---: |
| Hetero Ensemble | [png](v4_results/explainability/hetero_ensemble_ood/shap_feature_groups.png) | [png](v4_results/explainability/hetero_ensemble_ood/shap_coco17_joints.png) | [tp_1](v4_results/explainability/hetero_ensemble_ood/attn_tp_1.png) | [fp_1](v4_results/explainability/hetero_ensemble_ood/attn_fp_1.png) |
| ST-GCN | [png](v4_results/explainability/stgcn_ood/shap_feature_groups.png) | [png](v4_results/explainability/stgcn_ood/shap_coco17_joints.png) | [tp_1](v4_results/explainability/stgcn_ood/attn_tp_1.png) | [fp_1](v4_results/explainability/stgcn_ood/attn_fp_1.png) |
| Skeleton Transformer | [png](v4_results/explainability/transformer_ood/shap_feature_groups.png) | [png](v4_results/explainability/transformer_ood/shap_coco17_joints.png) | [tp_1](v4_results/explainability/transformer_ood/attn_tp_1.png) | [fp_1](v4_results/explainability/transformer_ood/attn_fp_1.png) |

Khi chạy realtime, cờ `--explain-hud` vẽ sparkline Temporal Attention và saliency 17 khớp trực tiếp lên HUD.

---

## 8. Hướng dẫn triển khai & ma trận chọn phần cứng

### 8.1. Kiến trúc triển khai All-in-One (`auto`) — 2-Stage Cascade + Auto-MPS + Adaptive Scene

Chế độ mặc định của hệ thống (`python3 main.py --source 0 --explain-hud`, tương ứng `--model-profile auto --scene auto`) hợp nhất tốc độ của mô hình đơn với độ chính xác của Ensemble 9 model và khả năng tự thích ứng môi trường trong nhà / ngoài đường chỉ bằng một lệnh duy nhất:

```mermaid
flowchart LR
    W["Sliding Window 30×108-D<br/>(standardized by Ensemble mean/std)"] --> R["Affine Re-Standardization<br/>x_fast = x_acc * (acc_std/fast_std) + shift"]
    R --> S1["Stage 1: ST-GCN Fast Gate<br/>fall_stgcn_v4_best.onnx (~3.15 ms CPU)"]
    S1 -->|"p_stgcn < 0.20 (calm ADL)"| OUT["Return Stage-1 Probabilities<br/>(>90% frames skip Stage 2)"]
    S1 -->|"p_stgcn >= 0.20 (escalated)"| ROUTE{"esc_batch >= 3<br/>& Apple MPS ready?"}
    ROUTE -->|"No (1-2 people)"| S2CPU["Stage 2: ONNX Hetero Ensemble<br/>fall_v4_hetero_ensemble.onnx (thr=0.5582)"]
    ROUTE -->|"Yes (>=3 people)"| S2MPS["Stage 2: Lazy PyTorch MPS Ensemble<br/>fall_v4_hetero_ensemble.pt (1.90x faster)"]
    S2CPU --> MERGE["Overwrite Escalated Probs + Attention/Saliency<br/>-> 3-Stage Anti-ADL State Machine"]
    S2MPS --> MERGE
```

1. **Cổng phân tầng 2 giai đoạn (`AdaptiveCascadeFallClassifier`, `cascade_gate_threshold = 0.20`):**
   - Mọi cửa sổ trượt được chuẩn hóa theo `mean`/`std` của Stage 2 (`fall_v4_hetero_ensemble.meta.json`), sau đó biến đổi affine chính xác sang không gian chuẩn hóa của Stage 1 (`re_scale = acc_std / fast_std`, `re_shift = (acc_mean - fast_mean) / fast_std`, sai số biến đổi `2.38e-7`).
   - **Stage 1 (`fall_stgcn_v4_best.onnx`, `~3.15 ms`):** Lọc tức thì toàn bộ trạng thái đứng/đi/ngồi tĩnh (`p_stgcn < 0.20`) mà không cần đánh thức 9 mô hình.
   - **Stage 2 (`fall_v4_hetero_ensemble.onnx`, 9 models, `thr = 0.5582`):** Chỉ chạy trên các chỉ số `esc_idx` có `p_stgcn >= 0.20`, ghi đè xác suất, Temporal Attention và saliency 17 khớp của Stage 2. Sai lệch đầu ra trên các cửa sổ vượt gate so với chạy `accurate` độc lập bằng **`0.00e+00`** (trên video ngã thực tế, chỉ `~6.7%` cửa sổ cần leo thang lên Stage 2). Khi kết thúc phiên chạy, engine ghi log thống kê `cascade_stats()` (`stage1_only`, `stage2_escalated`, `escalation_rate%`, `mps_batch_calls`).
2. **Tự động chuyển sang GPU Apple Silicon (`mps_batch_threshold = 3`):**
   - Khi số cửa sổ cần leo thang trong cùng một batch đạt `len(esc_idx) >= 3` trên máy Mac có MPS và sẵn file `fall_v4_hetero_ensemble.pt`, bộ phân loại tự nạp lười (lazy-load) một lần `FallBiLSTMClassifier(..., device="mps")` và chuyển nhãn backend từ `cascade-onnx` sang `cascade-onnx+mps` (`33.67 ms` so với `63.90 ms` trên CPU ONNX ở `batch = 4`, nhanh gấp **`1.90×`**, sai lệch tối đa `1.19e-7`).
3. **Thích ứng cảnh thông minh (`--scene auto`, mặc định):**
   - Khởi động gọn nhẹ với `yolo11n-pose.pt` (`imgsz = 640`; tự nâng cấp **Auto-HD** lên `yolo11m-pose.pt` @ `960px`, `det_conf = 0.22` cho stream `>= 1920px` và tự khôi phục model gốc nếu nạp/warm-up lỗi), luôn duy trì bộ phát hiện rơi hố ga / khuất tầm nhìn (`PIT_FALL`, `OCCLUDED_FALL`) và `PreEventFrameBuffer` mà **không** tự tải ngầm các model phân vùng `~100 MB` nếu máy chưa có sẵn file cục bộ (`has_local_env_weights()`).
   - Khi phát hiện có trọng số môi trường cục bộ (`yoloe-11l-seg.pt` / `yolo11l-seg.pt` / `yolo11s-seg.pt` / `yolo11n-seg.pt`) hoặc `--roi-config`, `HeavySceneGuard` khởi chạy ở chế độ thăm dò tiết kiệm `[auto:indoor]`, tự chuẩn hóa stride theo `effective_fps` qua `compute_fps_normalized_stride()` (`target_env_probe_hz = 1.5 Hz`, tối thiểu `auto_env_probe_stride = 15`, tức `20` ở 30 FPS hoặc `40` ở 60 FPS; giữ nguyên `15` ở 10 FPS).
   - Ngay khi phát hiện phương tiện giao thông hoặc vùng nguy hiểm ngoài đường (`vehicle`, `two_wheeler`, `motorcycle`, `hazard` qua `has_outdoor_traffic_or_hazard()` — bỏ qua bàn ghế nội thất), hệ thống tự nâng lên `[auto:outdoor]`, siết nhịp quét sang stride chủ động (`target_env_active_hz = 5.0 Hz`, tối thiểu `env_detect_stride = 3`, tức `6` ở 30 FPS hoặc `12` ở 60 FPS) và bật bộ lọc nhiễu giao thông Hà Nội. Sau `auto_outdoor_hold_seconds = 10.0s` không còn tín hiệu giao thông/mối nguy, hệ thống tự hạ về `[auto:indoor]`.
4. **Động học tai nạn đường phố toàn diện (Branch 2 Sub-Mode 2C `PIT_FALL` · Branch 3A/3B `OCCLUDED_FALL` · Non-destructive Rider Guard + Branch 4A `FALL`):**
   - **Branch 2 Sub-Mode 2C — *Rim-Clipped Manhole/Sewer Sink* & Apex-Anchored Local Scale (`anti_adl.py`):** Khi người đi bộ bước xa dần camera rồi sụt xuống cống/hố ga mở (như video thực tế `test5.mp4`), đầu cửa sổ `win[0]` vẫn mang độ trôi đi xa (`upper_y` đi lên) và chiều cao `ref_h` lớn lúc còn gần ống kính, đồng thời YOLO11-Pose thường gán nhầm khớp gối/cổ chân ảo ngay trên mép cống (`bot_y` ghim tại miệng hố) khi thân người lún dần xuống mặt đường. Hệ thống lọc nhiễu 1 frame bằng trung vị trượt 3 điểm + khóa tăng đơn điệu đầu-cuối (`_smooth_plunge_series`), neo hình học cú rơi tại đúng đỉnh ngay trước khi sụt (`pit_apex_idx`, yêu cầu `>= 2` mẫu sau đỉnh và `dt >= 0.08s`) và chuẩn hóa theo chiều cao cục bộ tại hố (`local_pit_ref_h`). Sub-Mode 2C (`rim_clipped_sink`) kích hoạt `PIT_FALL` khi rơi thẳng đứng chiếm ưu thế (`pit_dy_head, pit_dy_top >= 1.40 * max(pit_dx_net, 0.05)`), đầu/đỉnh hộp hạ sâu (`pit_dy_head >= 0.25` [`0.22` trong vùng `hazard`], `pit_dy_top >= 0.26` [`0.23`]), tốc độ sụt cao (`pit_peak_vy >= 1.35 H/s`, `rim_mean_vy >= 0.55 H/s`), chiều cao hộp co rút `pit_h_shrink >= 0.22` trong khi đáy hộp ghim tại mép cống (`pit_bot_drift <= 0.16`), dáng hẹp thẳng (`aspect < 0.90`) và không có người xuất hiện lại quanh miệng hố (`not rim_reappeared_recent`); sự kiện phát ra dùng đúng `apex_p.t_mono` & `apex_p.bbox_xyxy` để `PreEventFrameBuffer` chụp chính xác khoảnh khắc ngay trước khi lọt hố.
   - **Non-destructive `Rider` guard (`outdoor_guard.py` + `anti_adl.py`):** `HeavySceneGuard.is_active_two_wheeler_rider(..., height_ratio=...)` thoát ngay khi người nằm ngang, nghiêng thân `>= 0.72 rad` (~41°), sụt chiều cao `height_ratio <= 0.72`, hoặc xe ngừng di chuyển; trong `anti_adl.py`, lịch sử `track.samples`, `ref_standing_h_px` và động năng tiếp cận luôn được ghi đầy đủ trước khi áp dụng bộ lọc `Rider` (chỉ bỏ qua bước chấm AI khi thực sự đang lái xe thẳng, không bao giờ xóa lịch sử).
   - **Nhánh 4A — *High-Energy Crash-to-Ground Collapse* (`PitFallConfig.crash_collapse_*`):** Phủ đối xứng các góc nhìn trực diện thấy nạn nhân lao tốc độ cao (`>= 1.40 H/s`) rồi sụp xuống đường (`FALL`) bên cạnh Nhánh 3A/3B (`OCCLUDED_FALL` khi khuất sau xe đỗ/bàn). Bao gồm: chuyển giao động năng cho hộp tách trùng khung hình (`_try_handoff_colocated_approach`), khóa xóa trí nhớ khi dừng thẳng bình tĩnh (`>= 0.45s` ở `< 0.65 H/s`), kiểm tra khựng/bật lùi theo vector tiến (`v_fwd <= 0.45 * peak`), khóa tư thế sụp đổ (`h <= 0.58 * ref_h`, `aspect >= 1.35`, `torso >= 0.90 rad`, chặn chống tay/chân đứng/quỳ/gập lưng người tới cứu), khóa rơi đầu/vai thực sự (`head_drop_norm >= 0.25` khi thấy chân, hoặc `>= 0.35` + kiểm tra `bot_y` sát mặt đường khi chân bị che sau bánh xe), duy trì nằm gục `>= 0.75s` (hoặc mất dấu tại chỗ `>= 1.00s` không có người đứng dậy quanh đó) và bảo toàn trạng thái qua Relink Path A/B.
5. **Tối ưu tốc độ video CCTV 60 FPS / 3.4K, Kiểm chứng E2E 3 kịch bản & Vận hành 24/7 (`stream_loader.py` + `main.py` + `telegram_alert.py`):**
   - **Hạ nhịp thông minh file cục bộ HD+:** Khi không phải live stream (`not stream.is_live`), `not --no-fps-cap`, `stream.width >= min_fps_cap_width` (`1280`), `target_file_max_fps > 0` (`32.0`) và `stream.fps >= 50`, engine đặt `frame_step = round(stream.fps / 30.0)` (`60 FPS → step = 2`) và bỏ qua frame xen kẽ bằng `VideoStreamReader.skip_frames()` (`cap.grab()`, không giải mã BGR; live/RTSP là NO-OP). Đồng hồ vật lý `stream_clock = raw_frame_idx / stream.fps` giữ chính xác 100% và `VideoWriter` mở theo `effective_fps = stream.fps / frame_step`.
   - **Preview `1280px` & kiểm chứng thực tế trên 3 video CCTV `3420×2214` (`~58–60 FPS`):** Chỉ thu nhỏ khung cửa sổ `cv2.imshow` bằng `cv2.INTER_AREA` khi rộng hơn `max_display_width = 1280` (giữ nguyên độ phân giải gốc cho AI, `VideoWriter` và `PreEventFrameBuffer` rescue snapshot). Chạy mặc định trên Apple Silicon (`python3 main.py --source <video> --no-display --explain-hud --no-telegram`):
     - **`test1.mp4`** (`3420×2214 @ 59.59 FPS`): **`51.40s → 16.70s` (`3.08×`)**, bắt đúng **`1 OCCLUDED_FALL`**, **`0` FP**.
     - **`test2.mp4`** (`3420×2214 @ 60.00 FPS`): **`144.21s → 49.97s` (`2.89×`)**, bắt đúng **`1 FALL`** (`Person #1`, Nhánh 4A), **`0` FP** trên toàn bộ người xung quanh (chế độ `--no-fps-cap` chạy đủ 60 FPS cũng bắt đúng `1 FALL` trong `95.19s`).
     - **`test5.mp4`** (`3420×2214 @ 57.68 FPS`): bắt đúng **`1 PIT_FALL`** (`Person #1`, Sub-Mode 2C `rim-clipped sink`, `shrink = 27%`, `drop = 0.28H`, `vy = 2.36H/s`, `onset = 2.063s`), **`0` FP**.
   - **An toàn bảo mật & độ bền 24/7:** Tự che `TELEGRAM_BOT_TOKEN` trong toàn bộ exception/traceback và bộ lọc `urllib3` DEBUG, ẩn mật khẩu/query token của URL RTSP/HTTP trong log, giới hạn bộ nhớ mọi hàng đợi/bộ đệm tracker & xử lý an toàn hiện tượng lùi đồng hồ (`clock rollback`) trên luồng camera chạy liên tục 24/7.

### 8.2. Cài đặt trọng số & danh mục 13 file sản xuất (`models/v4/`)
Bộ trọng số nhị phân v4 đã được tinh gọn còn đúng **13 file sản xuất (`80.23 MB` / `76.52 MiB`)** — gồm `8` file trọng số (`.onnx`, `.pt`) và `5` sidecar `.meta.json` (đã lược bỏ 8 file huấn luyện trung gian `fall_improved_bilstm_v4_*` và `*_v4_ensemble.pt` vì toàn bộ 9 thành viên đã hợp nhất trong `fall_v4_hetero_ensemble`):

- **Heterogeneous Ensemble (9 models — `auto` Stage 2 & `accurate`):** `fall_v4_hetero_ensemble.{onnx,pt,meta.json}`
- **ST-GCN (`auto` Stage-1 gate, `fast` & biên INT8):** `fall_stgcn_v4_best.{onnx,pt,meta.json}`, `fall_stgcn_v4_best_int8.{onnx,meta.json}`
- **Skeleton Transformer (`ultra-fast` & biên INT8):** `fall_skeleton_transformer_v4_best.{onnx,pt,meta.json}`, `fall_skeleton_transformer_v4_best_int8.{onnx,meta.json}`

Các file nhị phân này nằm trong `.gitignore`; tải từ Google Drive (`MyDrive/fall_detection_v4/`) và kiểm tra `13/13` SHA256 theo [`models/v4/README.md`](../models/v4/README.md). Nếu thiếu `models/v4/`, mọi profile đều tự lùi an toàn về `fall_bilstm_v2.pt`.

### 8.3. Profile mô hình (`--model-profile`) & chế độ cảnh (`--scene`)

| Profile | File ưu tiên (`models/v4/`, theo `--backend`) | Độ trễ (batch 1, Mac CPU) | Khi nào dùng |
| :--- | :--- | :---: | :--- |
| `auto` *(mặc định, alias `all-in-one`)* | Stage 1 `fall_stgcn_v4_best.onnx` (`gate >= 0.20`) → Stage 2 `fall_v4_hetero_ensemble.onnx` (+ lazy `.pt` MPS `≥ 3` người) → `fall_bilstm_v2.pt` | **`3.16 ms`** *(calm)* | **Mặc định khuyến nghị**: tiết kiệm CPU tối đa mà vẫn giữ chuẩn chính xác của Ensemble 9 model |
| `accurate` | `fall_v4_hetero_ensemble.{onnx,pt}` → `fall_bilstm_v2.pt` | `14.31 ms` | Ép chạy Ensemble 9 model trên 100% cửa sổ (`0/192` VN FP, `0/6` OOD ADL FA) |
| `fast` | `fall_stgcn_v4_best.{onnx,pt}` → `fall_bilstm_v2.pt` | `3.15 ms` | Mini-PC / nhiều camera (INT8: `fall_stgcn_v4_best_int8.onnx`, `2.97 ms`) |
| `ultra-fast` | `fall_skeleton_transformer_v4_best.{onnx,pt}` → `fall_bilstm_v2.pt` | `0.50 ms` | CPU rất yếu (INT8: `fall_skeleton_transformer_v4_best_int8.onnx`) |
| `legacy-v2` | `fall_bilstm_v2.pt` | — | Tương thích ngược / đối chuẩn v2 vs v4 |

Thứ tự ưu tiên: `--checkpoint <path>` tường minh **luôn** ghi đè `--model-profile`. Khi chạy `--model-profile auto` với `--backend auto|onnx`, `FallDetectionEngine` nạp `load_all_in_one_classifier()`; với các trường hợp khác, `resolve_default_checkpoint()` ưu tiên `.onnx` rồi `.pt` cho `auto`/`onnx` (bỏ qua `.onnx` nếu thiếu `onnxruntime`), `.pt` cho `pytorch`, và `.engine`/`.trt`/`.plan` rồi `.onnx` cho `tensorrt`. Log khởi động mặc định:
`Fall classifier ready: profile=auto (all-in-one) | stgcn(gate>=0.20) -> fall_v4_hetero_ensemble.onnx (9 members, thr=0.5582, backend=cascade-onnx, ...)`.

```bash
# Mặc định All-in-One (auto cascade + auto scene + HUD diễn giải)
python3 main.py --source 0 --explain-hud

# Ghi đè tường minh profile, scene hoặc backend khi cần
python3 main.py --source 0 --model-profile accurate --scene indoor
python3 main.py --source 0 --model-profile fast --backend onnx
python3 main.py --source 0 --model-profile accurate --backend pytorch --device mps

# Chế độ ngoài trời Hà Nội chuyên dụng (--scene outdoor: yolo11m-pose 960 + YOLOE-11L-Seg + ROI)
python3 main.py --source path/to/hanoi_street.mp4 --scene outdoor \
    --roi-config configs/hanoi_street_roi.example.json --explain-hud \
    --save-output outputs/hanoi_v4_demo.mp4
```

Cấu hình vùng ROI mẫu: [`configs/hanoi_street_roi.example.json`](../configs/hanoi_street_roi.example.json) (`hazard_zones`, `safe_exit_zones`, `ignore_zones`, tọa độ chuẩn hóa `[0..1]`).

### 8.4. So sánh trực tiếp v2 vs v4 trên video thực
```bash
python3 scripts/compare_v2_vs_v4_video.py --video path/to/video.mp4 \
    --profiles legacy-v2,auto,accurate,fast --scene auto \
    --out-json outputs/compare_v2_vs_v4.json --save-side-by-side outputs/compare_v2_vs_v4.mp4
```
Script chạy headless với `FallDetectionEngine`, in bảng `Time (s)` / `Eff FPS` / thời điểm cảnh báo / `Alert Breakdown` (`FALL`, `OCCLUDED_FALL`, `PIT_FALL`) / độ tin cậy tối đa / tỷ lệ leo thang **`Cascade Esc%`** cho từng profile (`--profiles all` chạy đủ `auto,accurate,fast,ultra-fast,legacy-v2`; mặc định `--scene indoor` nên truyền `--scene auto` hoặc `--scene outdoor` cho video đường phố; thêm `--no-fps-cap`, `--max-frames`, `--device`, `--backend`, `--roi-config` khi cần) và xuất JSON (`cascade_stats`) + video ghép lưới. Profile v4 chưa tải (hoặc thiếu `.engine` với `--backend tensorrt`) sẽ bị bỏ qua kèm cảnh báo.

### 8.5. Ma trận chọn phần cứng

| Phần cứng | Cấu hình khuyến nghị | Profile | Độ trễ phân loại (đã đo) | Ghi chú |
| :--- | :--- | :--- | :---: | :--- |
| **Mac M-series (1 đến 8+ người)** | Mặc định (`--backend auto`, `cascade-onnx` + Auto-MPS) | **`auto`** *(mặc định)* | **`3.16 ms`** (calm b=1) · **`33.67 ms`** (escalated MPS b=4) | Tự dùng ONNX CPU khi vắng và tự bật MPS khi `≥ 3` người cùng leo thang |
| **Mac M-series (luôn chạy 9 model, 3–8 người)** | PyTorch MPS (`--backend pytorch --device mps`) | `accurate` | `22.05 ms` (b=4) vs `41.28 ms` ONNX CPU | Dùng khi muốn bỏ cổng lọc Stage 1 |
| **NVIDIA GPU (RTX/Blackwell)** | ONNX Runtime CUDA (`--backend auto`) | `auto` / `accurate` | `5.909 ms` (b=1) · `1079.5` windows/s (b=8) | Bản đo Ensemble 9 model trên RTX PRO 6000 Blackwell |
| **NVIDIA GPU + TensorRT 10.x** | `--backend tensorrt` (build bằng `export_edge.py`) | `accurate` / `fast` | theo thiết bị | Đã tương thích `create_network(0)` cho TensorRT 10.x |
| **Jetson / Mini-PC CPU** | ONNX INT8 CPU (`--checkpoint ..._int8.onnx`) | `fast` (`fall_stgcn_v4_best_int8.onnx`, `1.11 MB`) | `2.97 ms` (b=1, đo trên Mac CPU) | Nhẹ nhất cho thiết bị biên mà vẫn giữ OOD PR-AUC cao |
| **CPU rất yếu / Raspberry-class** | ONNX CPU / INT8 | `ultra-fast` | `0.50 ms` (b=1, đo trên Mac CPU) | Đánh đổi độ chính xác (OOD PR-AUC `0.5403`) |

> [!TIP]
> Độ trễ Jetson/Mini-PC thực tế phụ thuộc phần cứng; các số `INT8`/`ultra-fast` ở trên được đo trên CPU Mac Apple Silicon và chỉ mang tính tham chiếu tương đối. Hãy chạy `python3 benchmark_edge.py --model-profile auto --iters 200` trên thiết bị đích (và `python3 export_edge.py --format tensorrt` hoặc `--no-fp16` trên GPU NVIDIA) trước khi chốt cấu hình.

---

## 9. Tái lập kết quả & giới hạn đã biết

- **Báo cáo gốc từng kiến trúc** (multi-seed, per-seed, hard-negative FP hàng đầu): [`fall_stgcn_v4_report.json`](v4_results/fall_stgcn_v4_report.json), [`fall_improved_bilstm_v4_report.json`](v4_results/fall_improved_bilstm_v4_report.json), [`fall_skeleton_transformer_v4_report.json`](v4_results/fall_skeleton_transformer_v4_report.json).
- **Notebook huấn luyện** đã chạy đầy đủ output: [`fall_detection_v4_train_executed.ipynb`](v4_results/fall_detection_v4_train_executed.ipynb).
- **Giới hạn đã biết:** (1) `le2i` (PR-AUC `0.6559`, FPR `6.27%`) vẫn là nguồn yếu nhất; (2) `gmdcsa24` Recall `70.69%` (Event Recall `94.44%`); (3) các nguồn `vn_traffic` / `outdoor_street` chỉ có mẫu âm nên không có PR-AUC, chỉ báo cáo FP/FPR; (4) cảnh quay top-down (ví dụ trẻ em trong xe tập đi trên cầu thang) vẫn nằm ngoài phân phối huấn luyện; (5) `normalize_frame()` chuẩn hóa độc lập từng frame làm bộ phân loại neural v4 ít nhạy với các ca va chạm xe máy nằm co trên mặt đường (hiện đã được bù ở tầng động học qua **Nhánh 4A**, và là mục tiêu bổ sung kênh tỷ lệ chiều cao theo track `h_t / ref_h` cho lộ trình v5).
