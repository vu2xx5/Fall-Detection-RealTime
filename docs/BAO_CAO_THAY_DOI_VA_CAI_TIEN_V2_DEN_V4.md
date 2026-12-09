# Báo Cáo Toàn Bộ Thay Đổi, Cập Nhật & Cải Tiến Hệ Thống Phát Hiện Té Ngã (v2 → v3 → v4 All-in-One)

> **Tài liệu đối chiếu kỹ thuật chi tiết** giữa phiên bản gốc **v2** (báo cáo giữa kỳ — commit khởi tạo `efde127`) qua các chặng nâng cấp **Runtime Hardening / Edge**, **v3 Modular Training**, **v4 SOTA Multi-Architecture & Outdoor Protection** đến phiên bản hoàn thiện hiện tại **v4 All-in-One Production**.
>
> - **Tài liệu đi kèm (ôn thi vấn đáp mã nguồn chi tiết từng file & từng hàm):** [`GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md`](GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md)
> - **Báo cáo số liệu thực nghiệm gốc & hướng dẫn triển khai:** [`V4_BENCHMARK_AND_DEPLOYMENT.md`](V4_BENCHMARK_AND_DEPLOYMENT.md)
> - **Quay lại tổng quan dự án:** [`README.md`](../README.md)

---

## Mục Lục

1. [Tổng quan tiến hóa hệ thống (v2 → v4 All-in-One)](#1-tổng-quan-tiến-hóa-hệ-thống-v2--v4-all-in-one)
2. [Bảng so sánh toàn diện: Bản cũ v2 vs Bản mới v4 All-in-One](#2-bảng-so-sánh-toàn-diện-bản-cũ-v2-vs-bản-mới-v4-all-in-one)
3. [Cập nhật Dữ liệu Huấn luyện (3 nguồn → 9 nguồn + Hard-Negative VN)](#3-cập-nhật-dữ-liệu-huấn-luyện-3-nguồn--9-nguồn--hard-negative-vn)
4. [Nâng cấp Kiến trúc Học sâu (1 model BiLSTM → 3 kiến trúc SOTA & Ensemble 9 models)](#4-nâng-cấp-kiến-trúc-học-sâu-1-model-bilstm--3-kiến-trúc-sota--ensemble-9-models)
5. [Cải tiến Quy trình Huấn luyện (Notebook rời rạc → Gói `training/` chuẩn hóa)](#5-cải-tiến-quy-trình-huấn-luyện-notebook-rời-rạc--gói-training-chuẩn-hóa)
6. [Đột phá Triển khai & Tăng tốc Edge: All-in-One 2-Stage Cascade + Auto-MPS](#6-đột-phá-triển-khai--tăng-tốc-edge-all-in-one-2-stage-cascade--auto-mps)
7. [Bổ sung Giải thích AI (Explainability): SHAP, Integrated Gradients & HUD Realtime](#7-bổ-sung-giải-thích-ai-explainability-shap-integrated-gradients--hud-realtime)
8. [Nâng cấp Anti-ADL, Tracking & Động học Tai nạn Đường phố (4 Nhánh Quyết định)](#8-nâng-cấp-anti-adl-tracking--động-học-tai-nạn-đường-phố-4-nhánh-quyết-định)
9. [Tối ưu Hiệu năng CCTV 60 FPS / 3.4K, Giao diện 4K, Bảo mật & Độ bền 24/7](#9-tối-ưu-hiệu-năng-cctv-60-fps--34k-giao-diện-4k-bảo-mật--độ-bền-247)
10. [Cập nhật Cấu trúc Thư mục, Công cụ mới & Dọn dẹp Repository](#10-cập-nhật-cấu-trúc-thư-mục-công-cụ-mới--dọn-dẹp-repository)
11. [Kết quả Kiểm chứng Định lượng & Hệ thống Kiểm thử Tự động (618 Tests)](#11-kết-quả-kiểm-chứng-định-lượng--hệ-thống-kiểm-thử-tự-động-618-tests)

---

## 1. Tổng quan tiến hóa hệ thống (v2 → v4 All-in-One)

Phiên bản cũ **v2** (`efde127`, báo cáo giữa kỳ) giải quyết tốt bài toán nhận diện té ngã trong phòng lab với mô hình đơn `ImprovedBiLSTM` (`fall_bilstm_v2.pt`, 432K tham số) trên 3 bộ dữ liệu, đạt `Event Recall = 97.70%` trên tập Test nội bộ. Tuy nhiên, khi đưa ra thực tế ngoài phòng lab (**SAFER Non-Lab OOD** và camera đường phố Việt Nam), bản v2 bộc lộ **5 điểm nghẽn nghiêm trọng**:

1. **Suy giảm Precision ngoài miền (Domain Shift):** Trên SAFER Non-Lab OOD, Precision tụt từ `68.88%` xuống **`23.45%`** (`PR-AUC = 0.4594`) do mô hình phụ thuộc mạnh vào "đường tắt hình học tĩnh" (`aspect_ratio + daspect` chiếm **`52.4%`** đóng góp SHAP — hễ nằm ngang hay gập người là nghi ngã) và dữ liệu huấn luyện bị SAFER trong nhà áp đảo (`96.42%`).
2. **Báo giả nặng ngoài đường phố Việt Nam:** Camera đường phố có xe máy/xe đạp lao nhanh, vật cản tĩnh, biển quảng cáo, chó mèo, và góc quay cao/rộng mà bộ dữ liệu v2 hoàn toàn chưa từng thấy.
3. **Bỏ sót tai nạn đặc thù ngoài trời & che khuất tức thời:** Người rơi thẳng xuống hố ga/cống mở (`PIT_FALL`) biến mất trong < 0.8s trước khi cửa sổ AI 30 bước kịp đầy; người lao xe đâm sau ô tô đỗ (`OCCLUDED_FALL`) hay ngã sụp trực diện ở tốc độ cao bị che chân khiến bộ phân loại xương độc lập từng khung gặp khó.
4. **Chỉ chạy PyTorch đơn luồng & thiếu cơ chế giải thích:** Chưa có ONNX Runtime / INT8 / TensorRT, chưa có Cascade phân tầng để vừa nhanh vừa chính xác, và chưa có công cụ SHAP / Attention để kiểm chứng mô hình đang nhìn vào đâu.
5. **Chưa tối ưu vận hành 24/7 và CCTV độ phân giải cao (3.4K / 60 FPS):** Chưa có hạ nhịp đọc khung không giải mã (`cap.grab()`), chưa có bảo vệ lùi đồng hồ (`clock rollback`), chưa lọc triệt để rò rỉ token Telegram trong traceback/`urllib3` và chưa giới hạn bộ nhớ lâu dài.

Toàn bộ các điểm nghẽn trên đã được giải quyết có hệ thống qua **5 chặng nâng cấp**:

```mermaid
flowchart TD
    V2["Chặng 1: Bản gốc v2 (efde127)<br/>3 datasets (298K win) · 1 ImprovedBiLSTM<br/>Anti-ADL cơ bản · PyTorch only · 6 file test"]
    R1["Chặng 2: Runtime Hardening & Edge/XAI (1b4ec77)<br/>Hardened 3-Stage Anti-ADL · bytetrack_fall.yaml<br/>ONNX/INT8/TensorRT · SHAP & --explain-hud"]
    V3["Chặng 3: Modular v3 Training (02333a3, 02f9cb6)<br/>Gói training/ · Asymmetric Focal + 2-Stage HNM<br/>Domain Augment · Multi-Seed · ffmpeg -an (fix Le2i)"]
    V4M["Chặng 4: v4 SOTA + Outdoor + 9 Datasets (248d128..33bc430)<br/>ST-GCN + Skeleton Transformer + Hetero Ensemble (9 models)<br/>6 datasets mới (gồm CCTV Đà Nẵng) · HeavySceneGuard + PIT/OCCLUDED_FALL<br/>Warmup 8→3 bước · EMA + AMP + Atomic Drive Resume"]
    V4P["Chặng 5: v4 All-in-One Production (Bản hiện tại)<br/>2-Stage Adaptive Cascade (--model-profile auto) + Auto-MPS<br/>--scene auto + Auto-HD 1920px · Sub-Mode 2C + 3B + Branch 4A Crash<br/>Tối ưu 60→30 FPS (3x) · HUD 4K · Audit Security · 618/618 tests"]

    V2 --> R1 --> V3 --> V4M --> V4P
```

---

## 2. Bảng so sánh toàn diện: Bản cũ v2 vs Bản mới v4 All-in-One

| Hạng mục | Bản cũ v2 (`efde127`) | Bản mới v4 All-in-One (hiện tại) | Mức độ cải thiện / Ý nghĩa |
| :--- | :--- | :--- | :--- |
| **Nguồn dữ liệu huấn luyện** | 3 nguồn (SAFER, Kaggle, OCCU) | **9 nguồn** (+ Le2i, URFD, CAUCAFall, GMDCSA-24, Outdoor Street, **CCTV giao thông Đà Nẵng**) + hỗ trợ Custom VN | Phủ đủ trong nhà, ban đêm, nằm ngủ, che khuất nặng và đường phố VN |
| **Tổng mẫu huấn luyện** | `298,140` cửa sổ (`7,098` nhóm) | **`303,760` cửa sổ** (`7,615` nhóm) + cân bằng nguồn `DynamicSourceHNMSampler` | Khắc phục SAFER áp đảo 96.4% và giữ chuẩn `target_pos_ratio = 0.30` |
| **Đặc trưng đầu vào** | 52-D raw → 108-D engineered | 52-D raw → 108-D (bit-exact `0.0` parity) + **`SkeletonStreamExtractor` mở rộng on-the-fly → 176-D** (thêm Bone 34-D + Acceleration 34-D) | Cung cấp cấu trúc xương & gia tốc bậc 2 mà không đổi schema 108-D |
| **Kiến trúc Deep Learning** | 1 model `ImprovedBiLSTM` (`432K` params, `1.74 MB`) | **3 kiến trúc dị thể × 3 seeds = 9 models** (`ImprovedBiLSTM` + `ST-GCN` ~1.3M + `Skeleton Transformer` ~1.6M) → `Heterogeneous Ensemble` (`29.1 MiB`) | Kết hợp ưu điểm RNN + Đồ thị xương (GCN) + Attention toàn cục |
| **Hàm mất mát & hiệu chuẩn** | `BCEWithLogitsLoss + pos_weight`, ngưỡng F2 (`0.4581`) | **Asymmetric Focal Loss** ($\alpha=0.35, \gamma_+=1.5, \gamma_-=2.5$) + **2-Stage HNM** (OHEM + Epoch HNM) + **Temperature Scaling** + ngưỡng `0.5582` ($F_1$, Event Recall ≥ 96%) | Cắt mạnh báo giả mà vẫn bảo toàn Recall sự kiện ngã |
| **Runtime & Tăng tốc Edge** | Chỉ PyTorch (`fall_bilstm_v2.pt`) | **2-Stage Adaptive Cascade (`--model-profile auto`)**: Stage 1 ST-GCN ONNX (`~3.15 ms`) → Stage 2 Ensemble 9 models + **Lazy Auto-MPS** (`≥ 3` người); hỗ trợ ONNX FP32/INT8 & TensorRT 8–10.x | Nhanh như 1 model nhẹ ở cảnh bình thường, chính xác như 9 models khi nghi ngã (`0.00e+00` sai số) |
| **False Positive nội bộ** | `1,513` FP (Test 69K) | **`423` FP** (Test 56.8K, 9 nguồn) | **Giảm 72% báo động giả** |
| **Hiệu năng OOD (SAFER Non-Lab)** | PR-AUC `0.4594` · Precision `23.45%` | **PR-AUC `0.5897`** · **Precision `46.39%`** · **`24/24`** Fall · **`0/6`** ADL FA | **+13.03 điểm PR-AUC**, **Precision gần gấp đôi (~2×)**, **0 báo giả ADL** |
| **Giao thông VN (CCTV Đà Nẵng)** | Chưa từng kiểm chứng / báo giả nhiều | **`0/192` FP (`0.00%` FPR)** | Triệt tiêu báo giả trên xe máy & người đi đường VN |
| **Explainability (XAI)** | Không có | Offline **SHAP / Integrated Gradients / Attention** + Realtime **`--explain-hud`** | Chứng minh giảm shortcut tĩnh `52.4% → 6.19%`, tăng động học `xy+vel` lên **`73.63%`** |
| **Nhánh phát hiện té ngã** | Chỉ 1 nhánh (BiLSTM + Anti-ADL) | **4 nhánh phối hợp:** Nhánh 1 (AI + Anti-ADL 3 tầng), Nhánh 2 (`PIT_FALL` 2A/2B/2C), Nhánh 3 (`OCCLUDED_FALL` 3A/3B), Nhánh 4A (Crash-to-Ground `FALL`) | Bắt trọn ngã thường, rơi hố ga/cống, lao xe sau ô tô đỗ và va chạm trực diện |
| **Bảo vệ cảnh quan & Tracking** | Không có scene guard; warmup `8` bước (~0.53s) | **`--scene auto`** (tự chuyển trong nhà/ngoài trời), **Auto-HD** `>=1920px` (`yolo11m-pose@960`), `HeavySceneGuard`, ROI zones, `PreEventFrameBuffer`, warmup **`3` bước (~0.13s)** | Khởi động AI nhanh hơn 4×, có ảnh cứu hộ ghép BEFORE/ONSET vs NOW |
| **Tốc độ xử lý CCTV 60 FPS / 3.4K** | Giải mã đủ mọi frame, hiển thị full-res | Tự hạ nhịp `60 → 30 FPS` bằng `cap.grab()` không giải mã BGR (`skip_frames`), preview giới hạn `1280px` | Nhanh hơn **`2.89× – 3.08×`** trên `test1.mp4` / `test2.mp4`, giữ nguyên độ chính xác đồng hồ |
| **Bảo mật & Vận hành 24/7** | Cơ bản; dễ lọt token ở debug log / chưa giới hạn RAM dài hạn | `weights_only=True`, che token Telegram ở mọi traceback/`urllib3`, che password/query URL RTSP, retry 429/5xx + rollback cooldown, chống `clock rollback`, giới hạn 1.000 snapshot | An toàn triển khai thực tế liên tục 24/7 |
| **Kiểm thử tự động (QA)** | 6 file test cơ bản (`verify_pipeline.py` + 5 file pytest) | **17 file test — `618/618` pytest passed + `5/5` `verify_pipeline.py` passed** | Bao phủ mọi kịch bản đối kháng FP/FN, outdoor, SOTA prediction audit, ONNX/Cascade |

---

## 3. Cập nhật Dữ liệu Huấn luyện (3 nguồn → 9 nguồn + Hard-Negative VN)

### 3.1. Mở rộng từ 3 lên 9 nguồn dữ liệu (`training/extract_public_datasets.py`)

Bản v2 chỉ dùng 3 nguồn (`SAFER`, `Kaggle`, `OCCU`). Bản v4 bổ sung thêm **6 nguồn dữ liệu thực tế mới** (và hỗ trợ thêm thư mục `custom_vn/`), nâng tổng số lên **`303,760` cửa sổ** (`19,750` Fall / `284,010` No_Fall) từ **`7,615` nhóm video độc lập**, chia `5-fold StratifiedGroupKFold (seed=42)` theo từng nhóm cảnh/người để đảm bảo không rò rỉ dữ liệu giữa Train và Test:

| # | Nguồn dữ liệu | Tình trạng | Cửa sổ | Fall | No_Fall | Nhóm | Mục đích bổ sung trong v4 |
| :-: | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| 1 | **SAFER-Activities** (In-Lab) | Có từ v2 | `287,474` | `15,401` | `272,073` | `79` | Chuỗi dài đa góc máy (gồm cả xe lăn) |
| 2 | **Kaggle** Fall-Video | Có từ v2 | `6,959` | `3,127` | `3,832` | `6,959` | Clip Fall / No_Fall cân bằng |
| 3 | **OCCU** | Có từ v2 | `3,707` | `399` | `3,308` | `60` | Ngã bị đồ đạc che khuất nặng |
| 4 | **Le2i** (ImVia) | **Mới (v3/v4)** | `2,103` | `305` | `1,798` | `190` | Góc quay thấp, phòng khách/văn phòng/quán cà phê, video cũ độ phân giải thấp |
| 5 | **Da Nang Vietnam Traffic CCTV** (`vn_traffic`) | **Mới (v4)** | `1,526` | `0` | `1,526` | `67` | **Hard-negative thực tế Việt Nam:** xe máy, người qua đường, giao thông đông đúc |
| 6 | **GMDCSA-24** | **Mới (v4)** | `903` | `271` | `632` | `160` | Bối cảnh thực, tắt đèn ban đêm (Lights-Off), **nằm ngủ trên giường** (chống báo giả ADL ngủ) |
| 7 | **CAUCAFall** | **Mới (v4)** | `505` | `198` | `307` | `10` | Ánh sáng tự nhiên/ban đêm, chia chặt theo từng chủ thể (`Subject.1..10`) |
| 8 | **URFD** (UR Fall Detection) | **Mới (v3/v4)** | `299` | `49` | `250` | `70` | Bộ chuẩn quốc tế cho ngã và ADL |
| 9 | **Outdoor Street** (`HumynLabs/Street-videos`) | **Mới (v4)** | `284` | `0` | `284` | `20` | **Hard-negative đường phố ngoài trời** đa góc quay |

### 3.2. Các cải tiến kỹ thuật quan trọng trong khâu xử lý dữ liệu

1. **Cô lập giải mã video bằng `ffmpeg -an` (`_iter_video_frames_safe`):** Các file `.avi` cũ của tập **Le2i** chứa luồng âm thanh MP3 bị lỗi header khiến bộ giải mã `mp3float` của OpenCV/FFmpeg làm sập tiến trình C++ (`corrupted size vs. prev_size`) trên Google Colab. Bản mới tách việc giải mã sang tiến trình con `ffmpeg -an -sn -dn` (tắt hẳn audio/subtitle) và truyền khung BGR qua pipe, kèm chạy **batched YOLO11-Pose (`batch_size=16`)** trên các khung chia hết cho `frame_stride` giúp nhanh gấp ~6× mà vẫn giữ đúng tuyệt đối chỉ số frame nhãn.
2. **Trích xuất đa người ngoài trời bằng ByteTrack + Bộ lọc nhiễu nhãn (`extract_multiperson_outdoor_tracks_raw52`):** Với video đường phố/giao thông đông người (`outdoor_street`, `vn_traffic`), hệ thống dùng ByteTrack tách từng người thành chuỗi riêng và áp dụng bộ lọc `filter_collapsed_outliers` (loại bỏ cửa sổ có từ `≥ 2` bước nằm ngang `angle ≥ 1.10 rad & aspect ≥ 1.30` hoặc `aspect ≥ 1.65`, hoặc `max(aspect) ≥ 1.75`) để tránh lọt nhầm cảnh tai nạn thật vào nhãn âm `y = 0`.
3. **Cân bằng nguồn + Bảo toàn tỷ lệ dương khi trộn nguồn âm thuần (`DynamicSourceHNMSampler`):** Trong v2, SAFER chiếm 96.4% dữ liệu. Trong v4, mỗi nguồn được cấp trọng số mục tiêu (`safer 0.26`, `kaggle 0.13`, `le2i 0.13`, `occu 0.10`, `caucafall 0.09`, `gmdcsa24 0.09`, `urfd 0.07`, `vn_traffic 0.07`, `outdoor_street 0.06`), sau đó **chuẩn hóa lại tổng khối lượng toàn cục** của lớp dương về đúng `target_pos_ratio = 0.30` và lớp âm về `0.70` để các nguồn chỉ có `y = 0` không làm loãng tỷ lệ Fall.
4. **Lưu trữ Disk-backed Memmap 52-D (`merge_sources_to_raw_memmap`):** Thay vì tạo tensor 108-D chiếm gấp đôi RAM trên Colab, v4 ghép toàn bộ 9 nguồn vào một file memmap `.npy` 52-D duy nhất đọc trực tiếp từ đĩa (`mmap_mode="r"`), chỉ tính 108-D on-the-fly sau khi augment trong `RawMemmapFallDataset`.

---

## 4. Nâng cấp Kiến trúc Học sâu (1 model BiLSTM → 3 kiến trúc SOTA & Ensemble 9 models)

### 4.1. Lớp trích xuất đa luồng nội tại `SkeletonStreamExtractor` (`model.py`)

Thay vì phải thay đổi định dạng cache hay phá vỡ tương thích ngược `108-D` với `features.py`, v4 chèn một mô-đun `nn.Module` nhẹ tên `SkeletonStreamExtractor` ngay đầu `forward()` của ST-GCN và Skeleton Transformer (100% tương thích ONNX opset-17):
- Từ tensor chuẩn hóa đầu vào `(B, T, 108)`, tự động tính trực tiếp trên GPU/CPU:
  - **Vector xương (`bone_xy`, 34 chiều):** `xy - xy[:, :, parent_idx, :]` theo cây giải phẫu 17 khớp COCO (`_COCO_PARENT_IDX`), nắm bắt hướng và độ co rút từng đốt xương bất biến theo tịnh tiến.
  - **Gia tốc bậc 2 (`acc`, 34 chiều):** đạo hàm sai phân của vận tốc `vel[:, 1:] - vel[:, :-1]` (bước 0 gán `0`), giúp tách biệt **va chạm/gia tốc đột ngột của cú ngã** với **chuyển động đều của ngồi/nằm xuống chậm**.
- Kết xuất đồng thời:
  - `nodes (B, 10, T, 17)`: 10 kênh cho mỗi khớp (`xy(2) + bone(2) + vel(2) + acc(2) + conf(1) + mask(1)`) dùng cho **ST-GCN**.
  - `glob (B, T, 6)`: 6 đại lượng toàn cục (`aspect, visible, mean_conf, torso_angle, dangle, daspect`).
  - `flat (B, T, 176)`: `108 + 34 + 34 = 176` chiều dùng cho **Skeleton Transformer**.

### 4.2. Ba kiến trúc bổ trợ lẫn nhau (`model.py` & `training/models.py`)

1. **`ImprovedBiLSTM` (Giữ nguyên từ v2 để tương thích & tái huấn luyện v4):**
   - `Linear(108→96) + LN + GELU + Dropout(0.35)` → 2 tầng BiLSTM (`hidden=96`, đầu ra `192`) → Dual Pooling (Additive Tanh Attention + Temporal Max-Pool → `384`) → Classifier Head (`384→96→1`).
   - Thế mạnh: mô hình hóa chuỗi tuần tự mượt, gọn nhẹ (~432K tham số).
2. **`STGCNFallNet` (Mới trong v4 — ~1.3M tham số):**
   - Dùng đồ thị giải phẫu COCO-17 chia **3 phân vùng có hướng** (`A_self`, `A_in` hướng tâm, `A_out` ly tâm) cộng thêm ma trận **học thích ứng `A_adapt`** (`nn.Parameter` khởi tạo bằng 0) giúp mạng tự học mối liên hệ giữa các khớp không kề nhau (ví dụ: đầu ↔ cổ chân khi ngã).
   - Xếp 4 khối `_AdaptiveSTGCNBlock` (`96 → 120 → 144 → 192` kênh), mỗi khối gồm Spatial Graph Convolution + **Multi-Scale TCN song song 3 hạt nhân thời gian (`k = 3, 5, 9`)** + Residual + `DropPath`.
   - Gộp Spatial Mean+Max Pool (`384`) với nhánh toàn cục `glob_proj` (`48`) → `432` → Temporal Attention + Temporal Max-Pool (`864`) → Head (`864→128→1`).
   - Thế mạnh: **kiến trúc đơn mạnh nhất** trên cả Test nội bộ (`PR-AUC 0.8925`) và OOD (`PR-AUC 0.5771`, `Precision 45.08%`).
3. **`SkeletonTransformerFallNet` (Mới trong v4 — ~1.6M tham số):**
   - Đầu vào `flat (B, T, 176)` → **Dual-Scale Conv1d Stem (`k=3` ∥ `k=5`)** (`d_model = 160`) + Positional Embedding học được → 4 tầng **`_PreNormTransformerBlock`** với **`_ExplicitMultiHeadSelfAttention`** (viết tường minh bằng `torch.matmul` + `softmax` thay vì fused SDPA để xuất ONNX opset-17 & TensorRT FP16 không bao giờ lỗi) + `DropPath`.
   - Temporal Attention + Max-Pool (`320`) → Head (`320→128→1`).
   - Thế mạnh: nắm bắt quan hệ dài hạn trên toàn cửa sổ 30 bước và có **độ trễ suy luận ONNX CPU cực thấp (`0.50 ms`)**.

### 4.3. Hợp nhất Dị Kiến trúc — Heterogeneous Ensemble 9 Models

Thay vì dùng 1 model đơn lẻ, v4 huấn luyện mỗi kiến trúc với **3 seed độc lập (`42, 102, 202`)** trên các inner fold khác nhau rồi hợp nhất cả 9 models vào duy nhất một checkpoint (`fall_v4_hetero_ensemble.pt` / `.onnx`):
- **Trọng số hợp nhất tỷ lệ theo Validation PR-AUC trung bình của từng kiến trúc:**
  - `ST-GCN` (3 seeds): **`0.3411`**
  - `ImprovedBiLSTM` (3 seeds): **`0.3331`**
  - `Skeleton Transformer` (3 seeds): **`0.3257`**
- **Chuẩn hóa affine riêng cho từng thành viên:** Do mỗi seed có `(mean_k, std_k)` và nhiệt độ `T_k` riêng, `FallBiLSTMClassifier` và `UnifiedEdgeExportModule` biến đổi đầu vào về đúng không gian của từng thành viên:
  $$x_k = x \cdot \frac{\sigma_{\text{ref}}}{\sigma_k} + \frac{\mu_{\text{ref}} - \mu_k}{\sigma_k}, \qquad p_{\text{ens}} = \sum_{k=1}^{9} w_k \, \sigma\!\left(\frac{\text{logit}_k(x_k)}{T_k}\right)$$
- **Ngưỡng quyết định hiệu chuẩn:** $\tau_{\text{hetero}} = \sum_a w_a \tau_a = \mathbf{0.5582}$.
- **Hiệu quả thực chứng:** Ensemble 9 models vượt mọi kiến trúc đơn ở cả PR-AUC (`0.8996`), F1 (`84.39%`), OOD PR-AUC (`0.5897`), giảm FP nội bộ từ `547–573` xuống **`423`** và đưa báo giả ADL OOD về đúng **`0/6`**.

---

## 5. Cải tiến Quy trình Huấn luyện (Notebook rời rạc → Gói `training/` chuẩn hóa)

Trong v2, toàn bộ code huấn luyện nằm lẫn trong 16 cell của `fall_detection_v2_train_clean.ipynb`. Từ v3/v4, toàn bộ logic được tách sạch thành gói Python tái sử dụng `training/` (8 file, 4.069 dòng) được kiểm thử tự động bằng `pytest`, còn `fall_detection_v4_train.ipynb` chỉ làm kịch bản điều phối gọn gàng (13 cell):

| Thành phần huấn luyện | Bản cũ v2 | Bản mới v4 (`training/`) | Lý do & Hiệu quả |
| :--- | :--- | :--- | :--- |
| **Hàm mất mát (Loss)** | `BCEWithLogitsLoss(pos_weight=√(neg/pos))` | **`AsymmetricFocalHNMWithLogitsLoss`** ($\alpha=0.35$, $\gamma_+=1.5$, $\gamma_-=2.5$, `label_smoothing=0.02`) | $\alpha=0.35$ & $\gamma_-=2.5 > \gamma_+$ phạt nặng mẫu âm khó (ngồi/cúi/nằm chậm) thay vì đẩy recall mù quáng |
| **Khai thác mẫu âm khó (HNM)** | Không có | **2 tầng HNM:** Level A **OHEM-lite** trong từng mini-batch (top 35% negative nhận trọng số `2.0×`, mẫu dễ `0.5×`) + Level B **Curriculum Epoch HNM** cập nhật mỗi 2 epoch từ epoch 4 ($m_i = \text{clip}(1 + 3p_i^2, 1, 4)$) | Tập trung năng lực mô hình vào đúng các pha ADL dễ gây báo giả nhất |
| **Hiệu chuẩn xác suất & Ngưỡng** | Không hiệu chuẩn; tối ưu theo $F_2$ (ưu tiên Recall gấp 4× Precision) | **`TemperatureScaler`** (L-BFGS tối ưu NLL trên Val) + **`choose_threshold_precision_aware`** (tối ưu $F_1$ với ràng buộc `Event Recall >= 0.96`) | Xác suất tin cậy trên dữ liệu OOD; Precision tăng mạnh mà không đánh rơi sự kiện ngã |
| **Tăng cường dữ liệu (Augmentation)** | Chỉ lật trái–phải + xóa ngẫu nhiên 1–5 khớp nửa sau cửa sổ | **7 phép biến đổi chuẩn hình học 2D đẳng hướng** (`raw52_to_aspect_kpts` ↔ `aspect_kpts_to_raw52`, nhanh ~15×): flip, speed warp `0.7×–1.4×`, roll `±18°`, perspective/shear, che khuất có cấu trúc (chân/một bên/cuối cửa sổ), giả lập rớt/kẹt frame, jitter tọa độ & conf | Chống lệch góc camera, tốc độ khung hình, che khuất đồ đạc & nhiễu YOLO thực tế |
| **Tối ưu & Ổn định huấn luyện** | AdamW + `ReduceLROnPlateau`, 1 seed, FP32 | **`ModelEMA`** (`decay=0.995` warmup-ramped) + **AMP (`bf16`/`fp16`)** + **Linear Warmup + Cosine Annealing** + **`auto_tune_config_for_gpu`** (tự tinh chỉnh batch/LR/workers cho T4/L4/A100/Blackwell) | Hội tụ mượt hơn, tổng quát hóa OOD tốt hơn, khai thác tối đa GPU Colab Pro |
| **Lưu vết & Khôi phục** | Lưu cuối buổi | **Atomic per-(architecture, seed) checkpoint & resume** (`_atomic_torch_save` dùng `os.replace`) lưu ngay lên Google Drive | Rớt kết nối Colab giữa chừng vẫn nối tiếp đúng seed đang chạy, không mất công huấn luyện |
| **Đo lường OOD Anti-ADL** | Chưa đánh giá tự động | **`evaluate_ood_with_anti_adl`** nâng cấp `_extract_positive_segments()` khớp từng phân đoạn ngã thực (`±60` frame) trên video dài nhiều lần ngã | Sửa lỗi đếm cũ từng gán cứng tối đa 1 sự kiện/video (vốn kéo tụt giả tạo `event_precision` trên 24 video multi-trial) |

---

## 6. Đột phá Triển khai & Tăng tốc Edge: All-in-One 2-Stage Cascade + Auto-MPS

### 6.1. Xuất & Đóng gói đa định dạng Edge (`export_edge.py` & `benchmark_edge.py`)

Bản v2 chỉ chạy bằng PyTorch `.pt`. Bản v4 bổ sung trọn bộ hạ tầng biên:
- **`UnifiedEdgeExportModule`:** Đóng gói cả model đơn lẫn **Heterogeneous Ensemble 9 models** (gồm đầy đủ affine rescale, temperature scaling và weighted attention) thành một file `.onnx` duy nhất, nhúng metadata JSON vào ngay trong proto ONNX + lưu sidecar `.meta.json`, và **tự động kiểm định sai số số học `< 1e-4`** trước khi chấp nhận file xuất.
- **Lượng tử hóa INT8 (`quantize_onnx_int8`):** Nén `ST-GCN` từ `3.89 MB → 1.11 MB` (`2.97 ms`) và `Skeleton Transformer` từ `4.54 MB → 1.31 MB` cho thiết bị biên / Mini-PC.
- **TensorRT FP16/FP32 (`export_classifier_tensorrt`, `TensorRTFallClassifier`):** Tương thích đồng thời **TensorRT 8.x, 9.x và 10.x** (tự động xử lý `EXPLICIT_BATCH` đã bỏ ở TRT 10.x, API `execute_async_v3` vs `v2`, và đồng bộ `caller_stream` trước khi thực thi CUDA).

### 6.2. Kiến trúc mặc định mới: All-in-One 2-Stage Adaptive Cascade + Lazy Auto-MPS (`--model-profile auto`)

Nếu chạy cố định 9 models trên mọi cửa sổ, độ trễ CPU Mac là `14.31 ms` (batch 1) và `41.28 ms` (batch 4), trong khi `> 90%` thời gian camera chỉ có người đứng/đi/ngồi bình thường. Bản v4 All-in-One giải quyết bài toán **tốc độ vs độ chính xác** bằng `AdaptiveCascadeFallClassifier` (`edge_runtime.py`):

```mermaid
flowchart LR
    IN["Batch cửa sổ (N, 30, 108)<br/>(chuẩn hóa theo Ensemble mean/std)"] --> AFF["Biến đổi Affine chính xác<br/>x_fast = x_acc*(σ_acc/σ_fast) + (μ_acc-μ_fast)/σ_fast<br/>(sai số ~2.38e-7)"]
    AFF --> S1["Stage 1: ST-GCN Fast Gate (ONNX CPU)<br/>~3.15 ms · Ngưỡng cổng gate = 0.20"]
    S1 -->|"p_fast < 0.20<br/>(>90% cảnh bình thường)"| RET["Trả ngay kết quả Stage 1<br/>(không đánh thức 9 models)"]
    S1 -->|"p_fast >= 0.20<br/>(nghi ngờ té ngã)"| CHK{"Số người vượt gate >= 3<br/>& có Apple Silicon MPS?"}
    CHK -->|"Không (1-2 người)"| S2C["Stage 2: ONNX CPU Hetero Ensemble<br/>9 models · thr=0.5582 · 14.31 ms"]
    CHK -->|"Có (>= 3 người)"| S2M["Stage 2: Lazy PyTorch MPS Ensemble<br/>9 models · 33.67 ms (nhanh gấp 1.90x)"]
    S2C --> OUT["Ghi đè xác suất + Attention + Saliency<br/>của Stage 2 tại đúng chỉ số vượt gate"]
    S2M --> OUT
```

- **Độ chính xác không suy hao:** Trên mọi cửa sổ vượt gate (`p_fast >= 0.20`), đầu ra của `auto` khớp **tuyệt đối `0.00e+00`** so với chạy `accurate` độc lập (CPU ONNX) và `1.19e-7` (Auto-MPS), trong khi trên video ngã thực tế chỉ khoảng `~6.7%` cửa sổ cần leo thang lên Stage 2!
- **5 Model Profiles linh hoạt (`config.py`):** `--model-profile auto` (mặc định, alias `all-in-one`), `accurate` (luôn chạy 9 models), `fast` (ST-GCN đơn `3.15 ms`), `ultra-fast` (Transformer đơn `0.50 ms`), `legacy-v2` (`fall_bilstm_v2.pt`). Nếu máy mới clone chưa tải `models/v4/`, mọi profile đều **tự lùi an toàn về `fall_bilstm_v2.pt`**.

---

## 7. Bổ sung Giải thích AI (Explainability): SHAP, Integrated Gradients & HUD Realtime

Bản v2 hoàn toàn là "hộp đen". Bản v4 bổ sung hệ thống giải thích hai tầng:

1. **Bộ phân tích Offline (`explainability.py`):**
   - Dùng `shap.GradientExplainer` (bọc trong `cudnn.flags(enabled=False)` để tránh lỗi cuDNN LSTM ở chế độ `.eval()`), tự động fallback sang **Exact Integrated Gradients** (thỏa mãn tiên đề Completeness) nếu thiếu thư viện `shap`, và fallback sang **Model-agnostic Blackbox Antithetic Rademacher IG** cho các file `.onnx` INT8 / `.engine` không có trọng số `.pt` song song.
   - Sinh tự động biểu đồ: phân rã **10 nhóm đặc trưng** (`shap_feature_groups.png`), bản đồ nhiệt **17 khớp giải phẫu COCO** (`shap_coco17_joints.png`), phân tích riêng các mẫu **False Positive** (`shap_fp_errors_only.png`), và biểu đồ **Temporal Attention 30 bước** kèm góc thân/aspect/vận tốc cho từng ca TP, FP, FN, TN_hard (`attn_*.png`).
   - **Phát hiện định lượng quan trọng nhất cho bảo vệ khóa luận:**
     - Ở **v2**, hai đặc trưng tĩnh `aspect_ratio + daspect` chiếm tới **`52.4%`** đóng góp quyết định (mô hình học đường tắt *"hộp ngang = ngã"* → dễ báo giả khi nằm ngủ/cúi).
     - Ở **v4 (Hetero Ensemble)**, nhóm tĩnh `aspect_ratio + daspect` giảm mạnh chỉ còn **`6.19%`**, còn động học thực sự **`xy_pos (48.63%) + velocity (25.00%) = 73.63%`** dẫn đầu; các khớp quan trọng nhất là `R-Ankle`, `L-Ankle`, `R-Ear`, `R-Wrist`, `R-Shoulder`.
2. **Giải thích Thời gian thực trên HUD (`--explain-hud`):**
   - `compute_fast_joint_importance()` (`model.py`) kết hợp Temporal Attention `α_t`, biên độ chuẩn hóa `|x_{t,d}|` và chuẩn L2 cột trọng số lớp chiếu đầu tiên (không cần backprop, tốn **`< 0.1 ms`**) để vẽ **sparkline Temporal Attention 30 bước** dưới thanh xác suất và **tô màu 17 khớp xương theo thang nhiệt độ** (xanh lơ → vàng → đỏ nóng) ngay trên video trực tiếp (`visualizer.py`).

---

## 8. Nâng cấp Anti-ADL, Tracking & Động học Tai nạn Đường phố (4 Nhánh Quyết định)

Đây là phần mở rộng lớn nhất về quy mô mã nguồn (`anti_adl.py`: `758 → 3,504` dòng; `features.py`: `563 → 999` dòng; thêm mới `outdoor_guard.py`: `1,331` dòng).

### 8.1. Nâng cấp cốt lõi cho Nhánh 1 (AI + Anti-ADL 3 tầng) & Tracking

- **Giảm độ trễ khởi động 4×:** Hạ `min_warmup_steps` từ `8` bước (`~0.53s`) xuống **`3` bước (`~0.13s` ở 30 FPS)** và loại bỏ nhãn `WARMUP` màu xám gây nhầm lẫn trên HUD (`bae3f47`).
- **Bộ lấy mẫu lại phân số 15.0 Hz (Fractional Phase Accumulator):** Thay vì đếm `valid_frames % 2 == 0` vốn sai nhịp khi camera chạy 10 FPS hay 60 FPS, `anti_adl.py` tích lũy thời gian thực hướng tới chu kỳ `target_dt = frame_stride / 30.0 = 0.0667s` (đúng 15 Hz như dữ liệu huấn luyện), ổn định trên mọi luồng `8–120 FPS`.
- **Chống nhiễu 1 frame không trễ (`_smooth_scalar_series` & `_matched_segment_pair`):**
  - `_smooth_scalar_series` dùng bộ lọc trung vị 3 điểm cho điểm trong và kiểm tra tính nhất quán chiều biến thiên ở điểm cuối (`0-lag` cho té thật, triệt 100% spike 1 frame).
  - `_matched_segment_pair` ghép đúng cặp trái–trái / phải–phải cho thân, đùi, cẳng chân để loại bỏ sai số góc chéo khi che khuất 1 bên.
- **Lấp đầy các bẫy ADL khó (hàng trăm test đối kháng):**
  - **`is_plank_arm_propped` (`features.py`):** Chặn triệt để bài tập chống đẩy, plank, burpee (cổ tay thẳng dưới vai, ngang mắt cá chân).
  - **Khóa chân/đùi/cẳng chân thẳng đứng & ngả ghế (`_is_horizontal_posture`):** Tách biệt ngã dọc trục 3D đồng phẳng (`collinear 3D axial fall`) với quỳ gối, cúi nhặt đồ, ngủ gục trên bàn, ngả sofa, và động tác vươn tay chữ Y.
  - **Khóa vận tốc hông thực & tư thế trước đó (`_has_rapid_fall_kinematics`):** Chặn trở mình trên giường (`had_non_horizontal_prior`), chặn cú rung camera cứng (`non_rigid_tumble`), chặn ngả ghế văn phòng (`min_hip_downward_velocity = 0.0085`), và cho phép bắt ngã lăn từ trên giường xuống sàn (`elevated horizontal plunge shortcut`).
  - **Khóa hoán đổi ID người đang ngủ (`_calm_sleeper_zones`):** Ghi nhớ vùng của người nằm yên tĩnh `≥ 8` bước; nếu có người đi ngang qua bị ByteTrack tráo ID với người ngủ, tự động phát hiện `displaced` và chặn báo giả `"Sleeper crossing swap"`.
  - **ByteTrack tùy biến (`bytetrack_fall.yaml`) + Relink 2 đường (`_try_relink_switched_track`):**
    - `track_high_thresh=0.18, track_low_thresh=0.15, new_track_thresh=0.18, track_buffer=45`.
    - **Path A (`≤ 1.0s`):** Nối lại ID đứt khi hộp đứng chuyển đột ngột sang hộp ngang, có khóa chặn nhảy góc phi vật lý (`≥ 6.0 rad/s` trong `< 0.25s`).
    - **Path B (`0.20s–3.50s`):** Phục hồi ngã bị mờ chuyển động / che khuất ngắn, kèm **3 khóa chống người đứng cạnh (bystander) cướp ID** của nạn nhân đang nằm.
    - **ID đơn điệu tăng (`_allocate_canonical_pid` + tombstones 300s):** Người mới bước vào không bao giờ tái sử dụng ID của người cũ vừa rời khung hình (tránh kế thừa nhầm cooldown Telegram 60s).

### 8.2. Bổ sung 3 Nhánh Vật lý Ngoài trời & Che khuất (`anti_adl.py` + `outdoor_guard.py`)

| Nhánh | Loại cảnh báo | Tình huống giải quyết | Cơ chế nổi bật & Khóa chống báo giả |
| :--- | :--- | :--- | :--- |
| **Nhánh 2** | `PIT_FALL` | Rơi xuống hố ga, cống mở, hố công trình (xảy ra quá nhanh `< 0.8s`, bỏ qua warmup AI) | Ghi quỹ đạo `PlungePoint` từ frame 1, làm mượt `_smooth_plunge_series`, **neo đỉnh cục bộ `pit_apex_idx`** để miễn nhiễm độ trôi phối cảnh khi đi xa camera. Gồm 3 chế độ con: **2A** (rơi tự do toàn thân), **2B** (lún mất chân từ dưới lên), và **2C `rim-clipped sink`** (bắt sụt cống dù YOLO gán chân ảo kẹt ở mép cống: co chiều cao `≥ 22%`, `bot_drift ≤ 0.16`, tốc độ rơi `≥ 1.35 H/s` — kiểm chứng trên **`test5.mp4`**). Chặn đi ra mép khung hình, đi xuống hầm bộ hành (`safe_exit`), xe chạy ngang che, hoặc lên xe đỗ. |
| **Nhánh 3A** | `OCCLUDED_FALL` | Đang ngã nặng (nghiêng `≥ 0.92 rad` hoặc nằm ngang + hông tụt `≥ 0.25H`) rồi khuất hẳn dưới bàn hoặc sau ô tô đỗ | Dùng `HeavySceneGuard.find_static_occluder()` xác nhận vật cản **đứng yên** (xác nhận sau `1.4s`; nếu không rõ vật cản thì chờ `3.65s` để ưu tiên Relink Path B). |
| **Nhánh 3B** | `OCCLUDED_FALL` | Lao xe tốc độ cao (`≥ 1.40 H/s`) không phanh (`tail ≥ 55%`) vào sau xe đang đỗ rồi biến mất quá `1.4×` thời gian đi ngang qua xe | Bắt buộc là xe tĩnh (`vehicle`), hướng vận tốc hướng vào xe, có che khuất tăng dần (mất chân/cắt hộp), và có khóa **Anti-Pass-Behind (`_has_far_side_reemergence`)**: nếu thấy người thẳng đứng đi vòng ra phía bên kia xe thì hủy cảnh báo vĩnh viễn (kiểm chứng trên **`test1.mp4`**). |
| **Nhánh 4A** | `FALL` | Tai nạn va chạm xe máy/chạy tốc độ cao ngã sụp trực diện ở mọi góc camera (khi người nằm co trên mặt đường khiến `normalize_frame` độc lập từng frame làm AI khó chấm cao) | 6 cổng vật lý đồng thời: (1) hủy ngay nếu đứng dậy, (2) ký ức tốc độ tiếp cận `≥ 1.40 H/s` (nhớ `3.5s`, **xóa sạch nếu dừng đứng bình tĩnh `≥ 0.45s`**), (3) khựng/bật lùi theo phương tiến `v_fwd ≤ 45%`, (4) hình học sụp đổ `h ≤ 0.58H, aspect ≥ 1.35, torso ≥ 0.90 rad` + chặn chống tay/quỳ/người cúi cứu, (5) đầu rơi thực sự `≥ 0.25H` (`≥ 0.35H` + kiểm sát mặt đường khi chân bị bánh xe che), (6) nằm gục bền vững `≥ 0.75s` (hoặc mất dấu tại chỗ `≥ 1.00s` không có người đứng dậy quanh đó). Kèm **Co-Located Duplicate-Box Handoff** và khử trùng lặp hộp tách (kiểm chứng trên **`test2.mp4`**). |

### 8.3. Adaptive Scene Guard (`--scene auto`), Auto-HD CCTV & Ảnh cứu hộ trước tai nạn

- **Chế độ mặc định `--scene auto` (`main.py` + `outdoor_guard.py`):**
  - Khởi động gọn nhẹ bằng `yolo11n-pose.pt @ 640px`.
  - **Auto-HD CCTV:** Nếu luồng đầu vào có chiều rộng `>= 1920px` (và người dùng không ép `--yolo-weights`/`--imgsz`), tự động nâng cấp lên `yolo11m-pose.pt @ 960px, det_conf = 0.22` (chỉ nạp khi đã có sẵn file cục bộ, có cơ chế **rollback về model gốc** nếu nạp hoặc warm-up lỗi).
  - **Tự thích ứng trong nhà ↔ ngoài trời:** Tự dò trọng số phân vùng cục bộ theo chuỗi `yoloe-11l-seg.pt → yolo11l-seg.pt → yolo11s-seg.pt → yolo11n-seg.pt` (**không bao giờ tự tải ngầm file ~100 MB** trong `auto`). Ở chế độ thăm dò `[auto:indoor]`, chỉ quét môi trường ở `~1.5 Hz`; ngay khi thấy `vehicle`/`two_wheeler`/`hazard` (bỏ qua bàn ghế), nâng lên `[auto:outdoor]` quét `~5.0 Hz`, giữ tối thiểu `10.0s` sau tín hiệu cuối cùng, rồi tự hạ lại về `[auto:indoor]`.
  - **Non-destructive Hanoi Rider Guard:** Chặn báo giả trên người đang lái xe máy bình thường, nhưng **luôn ghi đủ lịch sử `samples`, `ref_h` và động năng tiếp cận trước khi lọc**, và **nhả khóa ngay lập tức** khi người nghiêng `≥ 0.72 rad` (~41°), chiều cao sụt `≤ 0.72H`, nằm ngang hoặc xe ngừng chạy.
  - **Mask Pixel-Exact 5×5 & Clutter Filter:** Dùng mặt nạ phân vùng polygon `cv2.pointPolygonTest` trên lưới 5×5 thay vì chỉ hộp AABB (tránh xe đỗ chéo nuốt nhầm người đi bộ bên cạnh), cộng bộ lọc `filter_outdoor_clutter_detections` loại nhiễu nhỏ `< 24px`, vùng `ignore_zones`, chó mèo bị YOLO-Pose nhận nhầm thành người, và bóng cây/cột điện.
  - **Ảnh cứu hộ ghép 2 khung (`PreEventFrameBuffer.compose_rescue_snapshot`):** Lưu vòng đệm 3.5 giây ở 5 Hz; khi xảy ra `PIT_FALL` hoặc `OCCLUDED_FALL`, tự ghép ảnh **trái (BEFORE / ONSET có khung cam + mũi tên đỏ chỉ hướng rơi đúng đỉnh `apex`)** với **phải (NOW có hồng tâm định vị điểm biến mất)** rồi gửi thẳng về Telegram!

---

## 9. Tối ưu Hiệu năng CCTV 60 FPS / 3.4K, Giao diện 4K, Bảo mật & Độ bền 24/7

### 9.1. Tăng tốc gấp ~3× cho video CCTV 60 FPS / 3.4K (`stream_loader.py` + `main.py`)

- **Hạ nhịp thông minh không giải mã BGR (`skip_frames()` / `cap.grab()`):** Với file video cục bộ HD+ (`width >= 1280px` và `FPS >= 50`, không dùng `--no-fps-cap`), hệ thống tự chọn `frame_step = round(fps / 30)` (`60 FPS → step = 2`) và nhảy qua frame xen kẽ bằng `cap.grab()` (không tốn chi phí giải mã màu BGR), giữ nguyên đồng hồ vật lý `stream_clock = raw_frame_idx / fps` chính xác 100% và xuất `VideoWriter` ở `effective_fps` để video xuất phát đúng tốc độ 1.0×.
- **Thu nhỏ riêng cửa sổ xem trước (`max_display_width = 1280`):** Chỉ thu nhỏ khung hình khi gọi `cv2.imshow` bằng `cv2.INTER_AREA`, giữ nguyên toàn bộ độ phân giải 3.4K/4K cho AI, `VideoWriter` và ảnh cứu hộ Telegram. Ở chế độ headless (`--no-display`, không ghi video, không có fall), **bỏ qua hẳn bước vẽ overlay** để tiết kiệm CPU.

### 9.2. Giao diện HUD co giãn theo độ phân giải (`visualizer.py`)

- Thêm `_compute_ui_scale(w, h)`: giữ nguyên `1.0` ở `≤ 1280×720` và phóng tỷ lệ mượt lên tới `2.5×` ở 1080p/3.4K/4K để chữ, xương, thanh xác suất và hồng tâm không bị bé xíu trên camera 4K.
- Tự động xếp banner đỏ `"ALERT: ..."` xuống dưới HUD góc trái khi khung hình hẹp (`< ~520px`) để không bao giờ bị đè chữ, và cắt chuỗi mượt bằng tìm kiếm nhị phân `_fit_text_to_width`.

### 9.3. Nâng cấp Bảo mật & Độ bền Vận hành 24/7

| Rủi ro thực tế | Giải pháp cứng hóa trong bản v4 | Vị trí mã nguồn |
| :--- | :--- | :--- |
| **Thực thi mã từ xa (RCE) khi nạp `.pt`** | Ép `torch.load(..., weights_only=True)` kèm allowlist tối thiểu cho NumPy | `model.py` (`_safe_checkpoint_globals`) |
| **Lộ `TELEGRAM_BOT_TOKEN` trong log/crash** | Gắn `_BotTokenRedactingFilter` lên logger `urllib3.*`, tự format traceback và che token (raw + URL-encoded + regex `/bot***/`) trước khi ghi log | `telegram_alert.py` |
| **Lộ mật khẩu RTSP / token query URL** | Che cả `user:pass@` (kể cả mật khẩu chứa ký tự đặc biệt `/ ? # @`) và mọi query param nhạy cảm (`token`, `secret`, `sig`, `X-Amz-Signature`…) | `stream_loader.py` (`redact_url_credentials`) |
| **Lỗi file `.env` có BOM Windows / inline comment** | Đọc `utf-8-sig`, bảo toàn `#` trong ngoặc kép, không ghi đè env hệ thống | `config.py` (`_load_dotenv`) |
| **Mất cảnh báo khi Telegram rate-limit / lỗi mạng** | Giao dịch cooldown 2 pha: tự retry HTTP **429** (tôn trọng `Retry-After`, tối đa 5s) và **5xx** (`0.25s`); nếu lỗi mã hóa, đầy queue hoặc gửi thất bại thì **rollback cooldown** để khung sau gửi lại ngay | `telegram_alert.py` (`trigger_alert`, `_send_telegram_photo`, `_rollback_cooldown`) |
| **Vỡ Markdown / vượt 1024 ký tự API Telegram** | Tự sanitize dấu `` ` ``/xuống dòng, cắt `extra_note` tối đa 400 ký tự trước khi bọc code span và tự co `source_label` đảm bảo `len(caption) <= 1024` | `telegram_alert.py` (`_build_caption`) |
| **Đầy ổ cứng / tràn RAM khi chạy 24/7** | Tự xóa ảnh cũ giữ tối đa `1,000` snapshot trong `alerts/`; giới hạn kích thước mọi `deque`/dict (`_evicted_canonical_pids ≤ 4096`, markers `≤ 64`, dọn cooldown hết hạn); cắt race-condition `cap.release()` khi thread RTSP đang kẹt C++ | `telegram_alert.py`, `anti_adl.py`, `stream_loader.py` |
| **Lùi đồng hồ / burst xả đệm RTSP** | `_normalize_monotonic_clock` phát hiện burst catch-up (`dt < 0.75 * nom`) để chống phóng đại vận tốc giả, và reset sạch trạng thái khi đồng hồ lùi (`dt < 0`) | `anti_adl.py`, `main.py`, `outdoor_guard.py` |

---

## 10. Cập nhật Cấu trúc Thư mục, Công cụ mới & Dọn dẹp Repository

### 10.1. Các file & thư mục mới được bổ sung so với bản v2

- **Runtime & Edge:** `edge_runtime.py`, `export_edge.py`, `benchmark_edge.py`, `explainability.py`, `outdoor_guard.py`, `bytetrack_fall.yaml`, `requirements-edge.txt`
- **Gói huấn luyện chuẩn hóa:** `training/__init__.py`, `training/config.py`, `training/models.py`, `training/losses.py`, `training/augmentations.py`, `training/datasets.py`, `training/trainer.py`, `training/extract_public_datasets.py`, `fall_detection_v4_train.ipynb`
- **Cấu hình mẫu, Công cụ so sánh & Quản lý trọng số:** `configs/hanoi_street_roi.example.json`, `scripts/compare_v2_vs_v4_video.py`, `models/v4/README.md` (danh mục 13 file sản xuất `80.23 MB` + SHA256)
- **Tài liệu & Kết quả thực nghiệm:** `docs/V4_BENCHMARK_AND_DEPLOYMENT.md`, `docs/v4_results/` (JSON benchmark, báo cáo 3 kiến trúc, notebook đã chạy thực tế, 48 hình SHAP/Attention), `docs/BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md`, `docs/GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md`
- **Kiểm thử mở rộng:** Thêm 11 file test chuyên sâu (`test_audit_*`, `test_swarm_*`, `test_v3_improvements.py`, `test_v4_sota_architectures.py`, `test_outdoor_and_pit_fall.py`, `test_v4_production_deployment.py`, `test_full_system_audit_regressions.py`).

### 10.2. Các file cũ / không cần thiết đã được dọn dẹp khỏi repository

- **Đã xóa 2 notebook huấn luyện thế hệ cũ:** `fall_detection_v2_train_clean.ipynb` và `fall_detection_v3_train.ipynb` (toàn bộ quy trình huấn luyện mới đã hợp nhất hoàn chỉnh vào `fall_detection_v4_train.ipynb` và gói `training/`).
- **Đã dọn sạch rác hệ thống & cache:** `.DS_Store`, `__pycache__/`, `.pytest_cache/`.
- **Tinh gọn trọng số sản xuất `models/v4/`:** Giữ đúng 13 file nhị phân + sidecar `.meta.json` (`80.23 MB`, nằm trong `.gitignore` và sao lưu trên Google Drive `MyDrive/fall_detection_v4/`); lược bỏ 8 file trung gian đã nhúng trong `fall_v4_hetero_ensemble`.
- **Giữ lại có chủ đích:** `fall_bilstm_v2.pt` (fallback an toàn & đối chuẩn `legacy-v2`), `yolo11n-pose.pt` (trọng số khởi động mặc định), `docs/KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md` (lưu trữ kịch bản báo cáo giữa kỳ), và các file cục bộ đã `.gitignore` (`test1.mp4`, `test2.mp4`, `test5.mp4`, `.env`, `models/v4/*`, `yolo11m-pose.pt`, `yolo11s-seg.pt`).

---

## 11. Kết quả Kiểm chứng Định lượng & Hệ thống Kiểm thử Tự động (618 Tests)

### 11.1. Bảng đối chứng định lượng v2 vs v4

| Mô hình | Test PR-AUC | Test Precision | Test Recall | Test F1 | Test FP | OOD PR-AUC | OOD Precision | Anti-ADL Fall | Anti-ADL ADL FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2** `ImprovedBiLSTM` (1 model) | `0.8875` | `71.18%` | `87.66%` | `78.56%` | `1,513` | `0.4594` | `23.45%` | — | — |
| v4 `ImprovedBiLSTM` (3 seeds) | `0.8836` | `81.87%` | `83.00%` | `82.43%` | `573` | `0.5402` | `38.62%` | `24/24` | `0/6` |
| v4 `ST-GCN` (3 seeds) | `0.8925` | `82.68%` | `83.77%` | `83.22%` | `547` | `0.5771` | `45.08%` | `24/24` | `1/6` |
| v4 `Skeleton Transformer` (3 seeds) | `0.8729` | `81.72%` | `80.01%` | `80.86%` | `558` | `0.5403` | `38.93%` | `24/24` | `1/6` |
| **v4 `HETEROGENEOUS_ENSEMBLE` (9 models)** | **`0.8996`** | **`85.93%`** | `82.90%` | **`84.39%`** | **`423`** | **`0.5897`** | **`46.39%`** | **`24/24`** | **`0/6`** |

### 11.2. Kết quả kiểm chứng trên 3 video CCTV thực tế `3420×2214` (`~58–60 FPS`)

Chạy bằng chế độ mặc định duy nhất (`python3 main.py --source <video> --no-display --explain-hud --no-telegram` trên Apple Silicon):
- **`test1.mp4`** (`59.59 FPS` — va chạm khuất sau xe đỗ): Thời gian xử lý giảm **`51.40s → 16.70s` (`3.08×`)**, bắt chính xác **`1 OCCLUDED_FALL`** (Nhánh 3B), **`0` FP**.
- **`test2.mp4`** (`60.00 FPS` — tai nạn xe máy ngã sụp trực diện): Thời gian xử lý giảm **`144.21s → 49.97s` (`2.89×`)**, bắt chính xác **`1 FALL`** (`Person #1`, Nhánh 4A), **`0` FP** trên toàn bộ người đứng xem/cúi xuống cứu.
- **`test5.mp4`** (`57.68 FPS` — đi bộ xa camera rồi rơi cống mở): Bắt chính xác **`1 PIT_FALL`** (`Person #1`, Sub-Mode 2C `rim-clipped sink`, `shrink = 25%`, `drop = 0.29H`, `vy = 2.42 H/s`), **`0` FP** và **`0` gai báo giả `is_moving` trên xe đỗ** suốt 547 khung gốc (đã loại bỏ hoàn toàn 2 gai `517 px/s` & `591 px/s` trước khi vá).

### 11.3. Kiểm thử tự động toàn hệ thống

- **`python3 -m pytest -q tests/`:** **`618/618 passed`** (0 failed, 0 errors) phủ 16 bộ test tự động từ feature parity, mô hình v4, Anti-ADL đối kháng, outdoor/pit/crash fall, cascade/ONNX/INT8/SHAP đến toàn bộ lỗi hồi quy full-system audit & SOTA prediction audit (`+16` test hồi quy mới).
- **`python3 tests/verify_pipeline.py`:** **`5/5 suites passed`** (nạp checkpoint, bit-exact parity `max_abs_diff = 0.00e+00`, Anti-ADL đa người, Telegram + cooldown 60s, chạy end-to-end trên video pixel thực).

### 11.4. SOTA Prediction Audit — 18 Lỗi Dự đoán Nghiêm trọng đã Soát & Vá

Trước khi đóng gói phát hành, toàn bộ đường ống suy luận từ trích xuất khớp xương đến 4 nhánh vật lý và bảo vệ cảnh quan ngoài trời đã được rà soát mã nguồn độc lập, phát hiện và vá triệt để **18 lỗi dự đoán biên (edge-case prediction bugs)** trên 5 module lõi kèm **16 bài test hồi quy mới** (`0` hồi quy trên 618 test và 3/3 video CCTV thực tế):

#### A. ML, Đặc trưng & Edge Runtime (6 lỗi — `features.py`, `model.py`, `edge_runtime.py`)
1. **Góc thân không cắt biên cho tư thế nằm bẹp cực rộng (`features.py`):** `extract_frame_sample` chuyển sang tính `torso_angle` trực tiếp trong không gian pixel (`_matched_segment_pair(kpts_xy, ...)`, vẫn giữ `torso_dy = dy_px / h_px` và giữ `normalize_frame`/`build_features` bit-exact 100%) để các ca nằm bẹp có `w_px / h_px > 5.0` không bị kẹp `aspect <= 5.0` làm méo góc thân dựng ngược.
2. **Sàn tỷ lệ cánh tay chống plank (`features.py`):** `is_plank_arm_propped` bổ sung điều kiện `arm_dy >= 0.20 * scale_px` để nạn nhân nằm gục sát sàn có tay đặt gần ngực không bị chặn nhầm là chống tay plank/hít đất.
3. **Kiểm định thống kê từng thành viên Ensemble (`model.py`):** `FallBiLSTMClassifier.__init__` kiểm tra nghiêm ngặt `mean`/`std` per-member (đúng shape `(feature_dim,)`, hữu hạn, `std >= 0`, lùi sạch về `mean`/`std` gốc khi `None`), ngăn `NaN` làm hỏng biến đổi affine `scale_k`/`shift_k`.
4. **Đồng bộ override & kẹp ngưỡng cổng Cascade (`edge_runtime.py`):** `AdaptiveCascadeFallClassifier.__init__` áp dụng đầy đủ `override_threshold`/`override_seq_len`/`override_frame_stride` lên `self.meta` qua `dataclasses.replace` và kẹp `gate_threshold <= meta.threshold` để mẫu dừng ở Stage 1 không bao giờ vượt ngưỡng quyết định mà chưa qua Stage 2.
5. **Định danh đầu ra ONNX/TensorRT, khử NaN & chia lô theo profile (`edge_runtime.py`):** Bổ sung `_resolve_named_io_outputs` (`"probs"`/`"attn_weights"`, fallback theo rank) cho cả `OnnxFallClassifier` và `TensorRTFallClassifier` (cả TRT 10 `_use_v3` lẫn TRT 8 `binding_is_input`/`get_binding_index`), sanitize `attn` TensorRT bằng `np.nan_to_num`, và tự chia chunk theo `_profile_max_batch` trong `_run_trt`.
6. **Phân giải file sibling & kiểm định kích thước tĩnh (`edge_runtime.py`):** `load_fall_classifier` & `load_all_in_one_classifier` tự tìm sibling `.pt` khi ép `backend="pytorch"` kèm đường dẫn `.onnx`/`.engine`/`.trt`/`.plan` và duyệt đủ `(".engine", ".trt", ".plan")` cho `backend="tensorrt"`; `OnnxFallClassifier`, `TensorRTFallClassifier` và `_parse_edge_metadata` kiểm định kích thước tĩnh `seq_len`/`feature_dim`, `raw_dim >= 1`, `frame_stride >= 1`, `std >= 0`, `temperature > 0` và làm sạch `proj_feature_weights`.

#### B. Anti-ADL, Tracking & 4 Nhánh Quyết định (9 lỗi — `anti_adl.py`)
1. **Đồng bộ đồng hồ ngoài `_eff_to_raw_mono` & tái khóa tăng FPS (`_normalize_monotonic_clock`):** Thêm `_eff_to_raw_mono` quy đổi mốc `_eff_mono` về miền `now_mono` gốc cho `is_occluded_by_moving_vehicle` và `FallConfirmationEvent.onset_mono` (giữ khớp ảnh cứu hộ sau RTSP catch-up burst); đồng thời cho phép tái khóa `_nominal_frame_dt` sau chuỗi tăng FPS ổn định dài (`>= 120` khung liên tiếp, `>= 3.0s`, `std/med < 0.15`, ví dụ `15 → 30 FPS`).
2. **Làm mới neo Nhánh 4A & thích nghi lùi sâu (`_update_approach_kinematics`):** Làm mới `pre_crash_ref_h_px`/`pre_crash_upper_y`/`pre_crash_bot_y` cho người đi thẳng ổn định (`aspect < 1.15`, `torso_angle < 0.60`, chống cúi tại chỗ) và cho phép thích nghi chiều cao đi xa dần (`depth_moved_away` + cửa reset bình tĩnh `is_upright_tall`) khi chiều cao thu nhỏ `> 25%` sau cột/cây.
3. **Tính `valid_dt` chuẩn khi nối lại ID qua mờ chuyển động (`_try_relink_switched_track`):** Dùng timestamp của `last_valid_sample` (fallback `samples[-1]`) thay vì `last_seen_time` đã bị khung nhiễu đẩy lên, sửa lỗi chặn oan `unphysical_snap`/`med_joint_dist` ở Path A và `max(dt, valid_dt) < 0.20` ở Path B.
4. **Siết chặt Luật 1 tư thế đứng khi khuất thân (`_is_upright_posture`):** Khi `not torso_ok` và `aspect < 0.80`, loại thẳng chân nằm ngang (`leg_angle >= 0.65`) hoặc vai nghiêng ngang (`sh_line_angle >= 0.55`) và yêu cầu bằng chứng hướng thẳng đứng dương (`head_sh_angle < 0.55`, `sh_line_angle < 0.40`, hoặc chân đứng `leg_angle < 0.55 & leg_dy_ratio >= 0.42`).
5. **Phá hòa vùng phẳng đỉnh hố & lún chân khi đi xa (`_evaluate_vanished_tracks` Nhánh 2 `PIT_FALL`):** Phá hòa các điểm phẳng ngang của `sm_upper_y` (`<= 0.01 * max(sm_h)`) về chỉ số muộn nhất ngay trước cú sụt (`pit_apex_idx`), và đánh giá 2B `bottom_up_sink` theo cả `(first_p, first_hip_y, ref_h)` lẫn `(apex_p, apex_hip_y, local_pit_ref_h)`.
6. **Bảo vệ người ngủ bị gộp/rơi track (`process_detections` pre-scan):** Đánh dấu `_calm_sleeper_zones[z_pid]` thành `displaced=True` (bảo toàn `ztime` gốc) khi track người ngủ mất khỏi `active_canonical_pids`, chặn báo giả khi người đi ngang hấp thụ hộp của người ngủ.
7. **Khóa xuất hiện đứng dậy dùng chung qua lịch sử (`_evaluate_vanished_tracks`):** Mở rộng `reappeared_upright_nearby` kiểm tra thêm `_recent_upright_appearances` (`t_app >= last_seen_time + 0.10`, `pid_app != track.person_id`, khoảng cách `<= 0.55 * max(ref_h, uscale)`), ngăn báo giả muộn `PIT_FALL`/`OCCLUDED_FALL` khi người đứng dậy rồi đi ra xa.
8. **Loại tự trùng ID ở Vanished 4A & cấm ghi tư thế sụp vào nhật ký đứng (`_evaluate_vanished_tracks`, `process_detections`):** Lọc `pid_app != track.person_id` trong kiểm tra `upright_reappeared` của Vanished 4A và không ghi các tư thế đã sụp đổ (`aspect >= 1.50` hoặc `h_px <= 0.65 * ref_h`) vào `_recent_upright_appearances`.
9. **Chịu nhiễu 1 nhịp ở cửa sổ xác minh nằm ngang & reset streak xung (`_update_track_decision`):** Duy trì mở rộng `max_verif_steps` (trần cứng `window + min_hits`, vẫn hủy khi `post_impact_upright_streak >= 2`) miễn là `is_horizontal or post_impact_horizontal_hits > 0`, và đưa `post_impulse_horiz_streak = 0` khi mất điều kiện `is_horizontal and recent_rapid_impulse`.

#### C. Outdoor Scene Guard (3 lỗi — `outdoor_guard.py`)
1. **Ghép 1-1 toàn cục & dự đoán vận tốc xe 2 bánh/ô tô (`update_obstacles`):** Thay ghép tham lam theo thứ tự detection bằng ghép cặp 1-1 tối ưu toàn cục (`candidate_pairs` ưu tiên IoU + khóa `scale_ratio >= 0.45`), dự đoán tâm `(tcx + vx*dt, tcy + vy*dt)` cho `vehicle`/`two_wheeler` kèm ngưỡng thu giữ thích nghi `dt` (`min(1.15, max(0.55, 0.45 + 2.5*dt))` khi `dt <= 0.45s`), giúp xe chạy nhanh ở `5 Hz` giữ liền mạch `obs_id` mà không sinh bóng ma tĩnh.
2. **Chặn triệt để gai `is_moving` giả trên xe đỗ (`update_obstacles`):** Bỏ nhánh tắt 1 khung `or (norm_speed >= 0.45)` để `tr.is_moving = (tr.moving_streak >= 2)` đòi `>= 2` nhịp chuyển động liên tiếp, bổ sung `_center_history (maxlen=4)` kiểm tra tốc độ ròng (`net_norm_speed >= 0.18` & `inst_norm_speed >= 0.15`) và suy giảm EMA `0.25×` khi `net_norm_speed < 0.15` — xóa sạch 2 gai báo giả trên xe đỗ ở `test5.mp4`.
3. **Bộ nhớ vật cản thích nghi theo nhịp quét FPS thấp (`update_from_frame`, `_effective_obstacle_memory`, `_prune_expired`):** Giữ nguyên `detect_stride=15` nhưng theo dõi chu kỳ khung/quét thực tế để tự mở rộng cửa sổ giữ vật cản tối đa `min(4.0, cadence_dt * 1.35 + 0.25)` khi camera FPS thấp (reset khi lùi đồng hồ, thu gọn khi giảm `detect_stride`), trong khi gọi trực tiếp `update_obstacles()` vẫn tuân thủ đúng `obstacle_memory_seconds`.
