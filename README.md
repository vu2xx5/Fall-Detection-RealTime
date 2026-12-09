# Fall Detection v4 SOTA — Real-Time Multi-Person Fall Detection & Telegram Alerts

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLO11-Pose](https://img.shields.io/badge/Pose-YOLO11--Pose%20%2B%20ByteTrack-0F766E)](https://docs.ultralytics.com/)
[![ONNX](https://img.shields.io/badge/Runtime-ONNX%20%7C%20MPS%20%7C%20CUDA-005CED)](docs/V4_BENCHMARK_AND_DEPLOYMENT.md)
[![Tests](https://img.shields.io/badge/Pytest-618%20Passed-16A34A)](#testing--quality-assurance)

**Hệ thống Phát hiện Té ngã Đa người và Cảnh báo Thời gian thực (v4 All-in-One)** — End-to-end pipeline chạy mặc định chế độ **All-in-One (`auto`)**, kết hợp **`YOLO11-Pose` + `ByteTrack`**, **108 đặc trưng sinh cơ học**, **2-Stage Adaptive Cascade** (`ST-GCN` fast gate `~3.15 ms` → **Heterogeneous Ensemble 9 models** + **Auto-MPS** khi `≥ 3` người), bộ lọc **Anti-ADL** động học 3 giai đoạn, **Adaptive Scene Guard (`--scene auto`)** (tự thích ứng trong nhà / ngoài đường + `PIT_FALL` / `OCCLUDED_FALL` + Pre-Event Rescue Snapshot) và **cảnh báo Telegram bất đồng bộ**.

> **Kết quả nổi bật v4 so với v2:** FP nội bộ **`1,513 → 423` (−72%)** · OOD PR-AUC **`0.4594 → 0.5897` (+13.03 điểm)** · OOD Precision **`23.45% → 46.39%` (~2×)** · **`0/6`** video ADL báo giả & **`24/24`** video ngã phát hiện trên SAFER Non-Lab · **`0/192` (`0.00%`) báo giả trên CCTV giao thông Đà Nẵng**.
> **Tài liệu dự án:**
> - **Báo cáo benchmark & triển khai:** [`docs/V4_BENCHMARK_AND_DEPLOYMENT.md`](docs/V4_BENCHMARK_AND_DEPLOYMENT.md) · **Trọng số & cài đặt:** [`models/v4/README.md`](models/v4/README.md)
> - **Chi tiết toàn bộ thay đổi & cải tiến (v2 → v4):** [`docs/BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md`](docs/BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md)
> - **Giải thích chi tiết toàn bộ mã nguồn (ôn thi vấn đáp):** [`docs/GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md`](docs/GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md)

---

## Table of Contents
- [System Architecture](#system-architecture)
- [Key Highlights](#key-highlights)
- [Dataset (9 nguồn)](#dataset-9-nguồn)
- [Results](#results) — [v2 vs v4 Ablation](#v2-vs-v4-ablation) · [Per-Source](#per-source-unseen-test) · [Latency](#inference-latency)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Testing & Quality Assurance](#testing--quality-assurance)

---

## System Architecture

```mermaid
flowchart LR
    A["Video Source<br/>Webcam / RTSP(S) / RTMP(S) / MP4"] --> B["YOLO11-Pose + ByteTrack<br/>17 COCO Keypoints · Monotonic Person IDs"]
    B --> C["Per-Person Sliding Window<br/>30 steps × 108-D Biomechanical Motion Features<br/>(15 Hz adaptive · +Bone/Acc → 176-D in ST-GCN/Transformer)"]
    C --> D1["Stage 1: ST-GCN Fast Gate<br/>~3.15 ms ONNX CPU · gate >= 0.20"]
    D1 -->|"p >= 0.20 (suspicious)"| D2["Stage 2: 9-Model Hetero Ensemble<br/>ST-GCN + Transformer + ImprovedBiLSTM<br/>thr = 0.5582 · ONNX / Lazy Auto-MPS (>=3p)"]
    D1 -->|"p < 0.20 (calm ADL)"| E["Anti-ADL State Machine<br/>Rapid Dynamics · Horizontal Verification<br/>Occlusion / Relink / Blur Recovery"]
    D2 --> E
    B -.->|"--scene auto | outdoor"| G["Adaptive / Hanoi Outdoor Guard<br/>PIT_FALL (2A/2B/2C Rim-Clipped) · OCCLUDED_FALL 3A/3B<br/>Branch 4A Crash-to-Ground · ROI · FPS Stride"]
    G --> E
    E -->|"Confirmed Fall"| F["Async Telegram Alerts<br/>Annotated JPEG · Pre-Event Rescue Snapshot<br/>Retry / Rollback · 60s Cooldown"]
    D2 -.->|"--explain-hud"| H["Realtime HUD<br/>Temporal Attention + COCO-17 Saliency"]
```

### Key Highlights
- **All-in-One (`auto`) 2-Stage Adaptive Cascade + Auto-MPS (Mặc định):** `--model-profile auto` (alias `all-in-one`) dùng **ST-GCN** (`~3.15 ms` ONNX CPU, hiệu chỉnh chuẩn hóa affine chính xác `2.38e-7`) làm cổng lọc nhanh Stage 1 và chỉ chuyển các cửa sổ nghi ngờ (`p ≥ 0.20`) sang Stage 2 **Heterogeneous Ensemble 9 models** (`thr = 0.5582`, sai lệch xác suất `0.00e+00` so với `accurate` độc lập). Khi có `≥ 3` người cùng vượt gate trên Apple Silicon, Stage 2 tự kích hoạt **PyTorch MPS** (`cascade-onnx+mps`, nhanh gấp **`1.90×`**).
- **Heterogeneous 3-Architecture Ensemble (9 models):** ST-GCN, Skeleton Transformer và ImprovedBiLSTM, mỗi loại 3 seed (`42, 102, 202`), hợp nhất bằng trọng số `0.3411 / 0.3257 / 0.3331`, ngưỡng hiệu chuẩn `0.5582`. Hỗ trợ **ONNX Runtime (CPU/CUDA)**, **PyTorch (MPS/CUDA/CPU)** và **TensorRT** (`--backend auto|onnx|pytorch|tensorrt`).
- **Adaptive Scene Guard (`--scene auto`, mặc định), Pit/Occluded/Crash Physics & Auto-HD CCTV:** Khởi động tức thì với `yolo11n-pose.pt` (`640px`) cho stream `< 1920px`, và tự nâng cấp **Auto-HD** lên `yolo11m-pose.pt` (`960px`, `det_conf = 0.22`, tự lùi an toàn về model gốc nếu thiếu/lỗi nạp trọng số) khi phát hiện CCTV `>= 1920px` (trừ khi ghi đè thủ công). Luôn bật:
  - **`PIT_FALL` (Nhánh 2A/2B & Sub-Mode 2C `rim-clipped sink`):** Bắt trọn cả rơi tự do toàn thân, lún từ chân lên và **rơi cống/hố ga khi đang đi xa dần camera** (neo đỉnh trước khi sụt `pit_apex_idx` với bộ lọc trung vị 3 điểm `_smooth_plunge_series` chống nhiễu 1 frame, chuẩn hóa theo chiều cao cục bộ `local_pit_ref_h` tại miệng hố, bắt hiện tượng hộp người co chiều cao `>= 22%` trong khi YOLO kẹt khớp chân ảo ở mép cống `pit_bot_drift <= 0.16`, và căn đúng `onset_mono`/`apex_p` cho ảnh cứu hộ trước tai nạn).
  - **`OCCLUDED_FALL` (Nhánh 3A/3B):** Ngã khuất sau vật cản tĩnh hoặc **va chạm tốc độ cao không phanh sau xe đứng yên** có khóa chống báo giả khi người đi vòng ra phía kia.
  - **Nhánh 4A High-Energy Crash-to-Ground (`FALL`):** Phủ góc nhìn trực diện mọi góc quay — bảo toàn lịch sử `track.samples`/`ref_h` qua **non-destructive Rider guard** (`torso >= 0.72 rad` / `height_ratio <= 0.72`), chuyển giao động năng hộp trùng khung hình, khóa reset khi dừng bình tĩnh `0.45s`, khựng động năng theo phương tiến, rơi đầu `upper_y` thực sự, chặn chống tay gối/cúi giúp người ngã, và giữ tư thế sụp đổ `>= 0.75s` hoặc mất dấu tại chỗ `>= 1.00s`.
  - **Pre-Event Rescue Snapshot & FPS-Normalized Guard:** Tự dò trọng số phân vùng cục bộ (`yoloe-11l-seg.pt` → `yolo11l-seg.pt` → `yolo11s-seg.pt` → `yolo11n-seg.pt`, không tự tải ngầm) với `compute_fps_normalized_stride()` (`~1.5 Hz` probe `auto:indoor` ↔ `~5 Hz` active `auto:outdoor`, giữ `10s`).
- **Tối ưu tốc độ CCTV 60 FPS / 3.4K (`2.89×–3.08×`) & Kiểm chứng E2E thực tế:** File video cục bộ HD+ (`width >= 1280px`, `FPS >= 50`) tự động hạ nhịp về `~30 FPS` (`step = 2`) qua `VideoStreamReader.skip_frames()` (`cap.grab()` không giải mã BGR, giữ nguyên `stream_clock = raw_frame_idx / fps` chính xác 100% và `VideoWriter` ở `effective_fps`; dùng `--no-fps-cap` để xử lý đủ mọi frame), chuẩn hóa tần suất `HeavySceneGuard` theo `effective_fps`, và chỉ thu nhỏ preview `cv2.imshow` về tối đa `1280px` (`max_display_width`, giữ nguyên khung full-res cho AI và ảnh cứu hộ). Kiểm chứng E2E mặc định trên 3 video CCTV thực tế `3420×2214` (`~58–60 FPS`): **`test1.mp4`** (`51.40s → 16.70s`, **`3.08×`**, đúng **`1 OCCLUDED_FALL`**, `0` FP), **`test2.mp4`** (`144.21s → 49.97s`, **`2.89×`**, đúng **`1 FALL`**, `0` FP trên người xung quanh), và **`test5.mp4`** (đúng **`1 PIT_FALL`** qua Sub-Mode 2C `rim-clipped sink`, `0` FP).
- **Domain generalization trên 9 nguồn dữ liệu** (`303,760` cửa sổ, `7,615` nhóm video), gồm CCTV giao thông Đà Nẵng và đường phố ngoài trời làm hard-negative → **`0/192` FP** trên giao thông VN.
- **Model profiles linh hoạt:** `--model-profile auto|accurate|fast|ultra-fast|legacy-v2` đổi nhanh giữa 2-Stage Cascade (`auto`), Ensemble cố định (`14.31 ms`), ST-GCN (`3.15 ms`), Transformer (`0.50 ms`) và v2; tự lùi về `fall_bilstm_v2.pt` nếu chưa tải `models/v4/`.
- **Explainability:** SHAP xác nhận v4 dựa vào **`xy_pos (48.6%) + velocity (25.0%) = 73.6%`**, còn đặc trưng tĩnh `aspect_ratio + daspect` giảm từ `52.4%` (v2) xuống `6.2%` (v4). Cờ `--explain-hud` vẽ Temporal Attention & saliency 17 khớp lên HUD.
- **Real-Time Multi-Person Tracking & Recovery:** Mặc định `yolo11n-pose.pt` gọn nhẹ (tự ưu tiên `yolo11s-pose.pt` nếu đặt sẵn cục bộ; tự nâng cấp `yolo11m-pose.pt @ 960` trên stream `>= 1920px` trong `--scene auto` hoặc khi dùng `--scene outdoor`), `det_conf = 0.15` + tuned `bytetrack_fall.yaml`, pre-warm GPU/MPS shaders, `warmup = 3` strided steps (`~0.13s` at 30 FPS), 15 Hz fractional resampler (ổn định 8–120 FPS), monotonic person IDs, ByteTrack ID-switch relink (`1.0s`), bystander & calm-sleeper guards, blur-fall recovery (`3.5s`). Hỗ trợ Webcam, RTSP/RTSPS/RTMP/RTMPS/HTTP(S) (auto-reconnect, che credential trong log) và file video.
- **3-Stage Kinematic Anti-ADL Filter:** (1) Rapid Dynamics, (2) Temporal & Post-Impact Horizontal Verification (`≥ 3` cửa sổ dương liên tiếp + `≥ 3/6` bước nằm ngang), (3) Occlusion & Tracking Resilience — chặn ngồi nhanh, cúi, quỳ, plank/burpee, nằm xuống chậm, trở mình trên giường… nhưng vẫn giữ ngã toàn thân, 3D axial, xe lăn và ngã bị che khuất.
- **Bit-exact feature parity** (`max_abs_diff = 0.0`) cho 108 đặc trưng sinh cơ học (`features.py`) giữa huấn luyện và suy luận (được `SkeletonStreamExtractor` trong `model.py` mở rộng on-the-fly thêm vector xương + gia tốc thành `176-D` cho ST-GCN & Skeleton Transformer); checkpoint `.pt` nạp an toàn bằng `weights_only=True`.
- **Hardened Non-Blocking Telegram Alerts, 24/7 Memory Safety & Multi-State HUD** (`NORMAL`, `OCCLUDED`, `ADL FILTERED`, `VERIFYING`, `FALL DETECTED`, `PIT FALL DETECTED`, `OCCLUDED FALL`, với `WARMUP` legacy ánh xạ sang `TRACKING`): tự che token bot trong mọi exception/traceback & log `urllib3` DEBUG, nạp `.env` an toàn với UTF-8 BOM, giới hạn caption 1024 ký tự, retry HTTP 429/5xx (`Retry-After`) + rollback cooldown, giữ tối đa 1,000 snapshot, cooldown 60s mỗi người và tự dọn bộ nhớ/đồng hồ lùi cho stream CCTV 24/7.

---

## Dataset (9 nguồn)

Huấn luyện trên **`303,760` cửa sổ** (`30 steps × 52 raw → 108 features`, `stride = 2`; Fall `19,750` · No_Fall `284,010`) từ **`7,615` nhóm video**, chia `5-fold StratifiedGroupKFold (seed = 42)` theo nhóm để tránh rò rỉ dữ liệu:

| Nguồn | Cửa sổ | Fall | No_Fall | Nhóm | Đặc điểm |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **SAFER** (Activities, In-Lab) | `287,474` | `15,401` | `272,073` | `79` | Chuỗi dài đa camera |
| **Kaggle** Fall-Video | `6,959` | `3,127` | `3,832` | `6,959` | Clip Fall / No_Fall cân bằng |
| **OCCU** | `3,707` | `399` | `3,308` | `60` | Che khuất nặng |
| **Le2i** | `2,103` | `305` | `1,798` | `190` | Coffee / Home / Office / Lecture |
| **Da Nang Vietnam Traffic CCTV** | `1,526` | `0` | `1,526` | `67` | Hard-negative: xe máy VN |
| **GMDCSA-24** | `903` | `271` | `632` | `160` | Thực tế, ngủ trên giường |
| **CAUCAFall** | `505` | `198` | `307` | `10` | Ban đêm, người chưa từng thấy |
| **URFD** | `299` | `49` | `250` | `70` | Ngã tiêu chuẩn |
| **Outdoor Street** | `284` | `0` | `284` | `20` | Hard-negative: đường phố |
| **Tổng** | **`303,760`** | **`19,750`** | **`284,010`** | **`7,615`** | — |

Tập OOD riêng: **SAFER Non-Lab** (`30` video, `18,525` cửa sổ) đánh giá end-to-end với Anti-ADL.

---

## Results

Số liệu từ [`docs/v4_results/v4_multi_arch_benchmark.json`](docs/v4_results/v4_multi_arch_benchmark.json) và [`docs/v4_results/edge_benchmark_v4.json`](docs/v4_results/edge_benchmark_v4.json); phân tích đầy đủ tại [`docs/V4_BENCHMARK_AND_DEPLOYMENT.md`](docs/V4_BENCHMARK_AND_DEPLOYMENT.md).

### v2 vs v4 Ablation

| Mô hình | Test PR-AUC | Precision | Recall | F1 | FP | OOD PR-AUC | OOD Precision | Anti-ADL Fall | Anti-ADL ADL FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v2 `ImprovedBiLSTM` | `0.8875` | `71.18%` | `87.66%` | `78.56%` | `1,513` | `0.4594` | `23.45%` | — | — |
| v4 `ImprovedBiLSTM` (3 seeds) | `0.8836` | `81.87%` | `83.00%` | `82.43%` | `573` | `0.5402` | `38.62%` | `24/24` | `0/6` |
| v4 `ST-GCN` (3 seeds) | `0.8925` | `82.68%` | `83.77%` | `83.22%` | `547` | `0.5771` | `45.08%` | `24/24` | `1/6` |
| v4 `Skeleton Transformer` (3 seeds) | `0.8729` | `81.72%` | `80.01%` | `80.86%` | `558` | `0.5403` | `38.93%` | `24/24` | `1/6` |
| **v4 `HETEROGENEOUS_ENSEMBLE` (9 models)** | **`0.8996`** | **`85.93%`** | `82.90%` | **`84.39%`** | **`423`** | **`0.5897`** | **`46.39%`** | **`24/24`** | **`0/6`** |

> v2 được đánh giá trên tập Test nội bộ `69,169` cửa sổ (3 nguồn); v4 trên tập Test `56,786` cửa sổ (9 nguồn). **SAFER Non-Lab OOD (30 video)** là điểm so sánh công bằng giữa hai thế hệ. Chỉ số `0/6` ADL FA đã tính đúng video có nhiều lần ngã — xem [giải thích multi-trial](docs/V4_BENCHMARK_AND_DEPLOYMENT.md#5-safer-non-lab-ood--anti-adl--sửa-lỗi-đo-multi-trial).

### Per-Source Unseen Test

`HETEROGENEOUS_ENSEMBLE`, ngưỡng `0.5582`:

| Nguồn | PR-AUC | Precision | Recall | F1 | FP / TN | FPR | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`vn_traffic`** (CCTV Đà Nẵng) | — | — | — | — | **`0 / 192`** | **`0.00%`** | **Không báo giả trên giao thông VN** |
| **`urfd`** | **`1.0000`** | `100.0%` | `87.50%` | `93.33%` | `0 / 39` | `0.00%` | `100%` Event Recall |
| **`occu`** | **`0.9981`** | `93.33%` | `100.0%` | `96.55%` | `5 / 989` | `0.50%` | `100%` Event Recall khi bị che khuất |
| **`kaggle`** | **`0.9955`** | `99.17%` | `95.55%` | `97.33%` | `5 / 764` | `0.65%` | |
| **`caucafall`** | **`0.9944`** | `96.00%` | `92.31%` | `94.12%` | `1 / 32` | `3.03%` | `100%` Event Recall |
| **`gmdcsa24`** | **`0.9730`** | `97.62%` | `70.69%` | `82.00%` | `1 / 107` | `0.93%` | **`0%` ADL FA** (không nhầm nằm ngủ) |
| `outdoor_street` | — | — | — | — | `1 / 70` | **`1.41%`** | `1` FP trên `71` cửa sổ |
| `safer` (In-Lab) | `0.8636` | `82.26%` | `79.51%` | `80.86%` | `389 / 50,739` | `0.76%` | |
| `le2i` | `0.6559` | `63.79%` | `64.91%` | `64.35%` | `21 / 314` | `6.27%` | Nguồn khó nhất (góc thấp, video cũ) |
| **SAFER Non-Lab OOD (30 video, + Anti-ADL)** | `0.5897` | `46.39%` | `71.49%` | `56.27%` | **`0/6` ADL FA** | — | **`24/24`** video ngã phát hiện |

### Inference Latency

Độ trễ bộ phân loại chuỗi (không gồm YOLO). Đầy đủ P50/P95/P99 xem [báo cáo benchmark](docs/V4_BENCHMARK_AND_DEPLOYMENT.md#6-độ-trễ-suy-luận-apple-silicon--nvidia-blackwell).

| Thiết bị | Backend | Mô hình / Chế độ | Batch = 1 | Batch = 4 |
| :--- | :--- | :--- | ---: | ---: |
| **Apple Silicon Mac** | `cascade-onnx` / `+mps` | **All-in-One `auto` (Stage 1 calm / Stage 2 Auto-MPS `≥3p`)** | **`3.16 ms`** | **`33.67 ms`** *(escalated)* |
| **Apple Silicon Mac** | ONNX CPU | `fall_v4_hetero_ensemble.onnx` (`29.1 MiB`, `accurate`) | **`14.31 ms`** | `41.28 ms` |
| **Apple Silicon Mac** | PyTorch MPS | `fall_v4_hetero_ensemble.pt` (`29.0 MiB`, `accurate`) | `18.63 ms` | **`22.05 ms`** |
| Apple Silicon Mac | ONNX CPU | `fall_stgcn_v4_best.onnx` (`3.7 MiB`, `fast`) | `3.15 ms` | `11.30 ms` |
| Apple Silicon Mac | ONNX INT8 CPU | `fall_stgcn_v4_best_int8.onnx` (`1.1 MiB`) | `2.97 ms` | `10.03 ms` |
| Apple Silicon Mac | ONNX CPU | `fall_skeleton_transformer_v4_best.onnx` (`4.3 MiB`, `ultra-fast`) | `0.50 ms` | `1.56 ms` |
| **NVIDIA RTX PRO 6000 Blackwell** | ONNX Runtime CUDA | Hetero Ensemble | **`5.909 ms`** (`169.2` win/s) | `6.939 ms` (`576.5` win/s) |
| NVIDIA RTX PRO 6000 Blackwell | PyTorch CUDA | Hetero Ensemble | `7.491 ms` (`133.5` win/s) | `7.715 ms` (`518.5` win/s) |
| NVIDIA host CPU | PyTorch FP32 CPU | Hetero Ensemble | `20.943 ms` (`47.7` win/s) | `35.615 ms` (`112.3` win/s) |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the v4 Weights
Bộ trọng số sản xuất v4 đã tinh gọn (**13 file, `~80.2 MB`**) **không nằm trong Git**. Tải từ Google Drive (`MyDrive/fall_detection_v4/`) và đặt vào `models/v4/` theo [`models/v4/README.md`](models/v4/README.md) (có bảng chọn model, checksum SHA256 và lệnh `rsync` khôi phục đúng 13 file). Nếu chưa có `models/v4/`, hệ thống tự lùi về `fall_bilstm_v2.pt` (đã track sẵn trong repo).

### 3. Configure Telegram Credentials (Optional)
```bash
cp .env.example .env
```
Edit `.env`:
```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
```
> **Note:** Open your bot in Telegram and send `/start` at least once before running. Never commit `.env`. If `.env` is not configured, the system runs in dry-run mode and still saves local snapshots under `alerts/`.

### 4. Run the System

**All-in-One default (1 lệnh duy nhất: 2-Stage Cascade + Auto-MPS + `--scene auto` + Explain HUD):**
```bash
python3 main.py --source 0 --explain-hud
```
Lệnh mặc định này tự động kích hoạt:
- **`--model-profile auto` (alias `all-in-one`):** Cổng lọc nhanh Stage 1 `ST-GCN` (`~3.15 ms` ONNX CPU, `gate >= 0.20`) → chỉ khi nghi ngờ ngã mới chạy Stage 2 `Heterogeneous Ensemble` (9 models, `thr = 0.5582`), và tự bật **PyTorch MPS** (`cascade-onnx+mps`) khi có `≥ 3` người cùng lúc.
- **`--scene auto`:** Khởi động nhẹ (`yolo11n-pose.pt` @ `640px`), tự nâng cấp **Auto-HD** (`yolo11m-pose.pt` @ `960px`, `det_conf = 0.22`) khi camera `>= 1920px` (nếu có file cục bộ và không bị ghi đè; tự lùi về model gốc nếu nạp lỗi), luôn bật `PIT_FALL` (gồm **Sub-Mode 2C `rim-clipped sink`** neo đỉnh cục bộ) / `OCCLUDED_FALL` / **Nhánh 4A Crash-to-Ground (`FALL`)** với non-destructive Rider guard + Pre-Event Rescue Snapshot; tự dò trọng số phân vùng cục bộ (`yoloe-11l-seg.pt`, `yolo11l-seg.pt`, `yolo11s-seg.pt`, `yolo11n-seg.pt`) với stride chuẩn hóa theo FPS (`~1.5 Hz` probe `auto:indoor` ↔ `~5 Hz` active `auto:outdoor`, giữ `10s`). Trên file cục bộ `>= 50 FPS` & `>= 1280px`, hệ thống tự lấy mẫu `~30 FPS` và thu nhỏ preview `cv2.imshow` tối đa `1280px` (thêm `--no-fps-cap` để ép xử lý đủ 60 FPS).

Log khởi động xác nhận rõ pipeline đã nạp:
`Fall classifier ready: profile=auto (all-in-one) | stgcn(gate>=0.20) -> fall_v4_hetero_ensemble.onnx (9 members, thr=0.5582, backend=cascade-onnx, ...)`

**Explicit model profile / scene / backend overrides:**
```bash
python3 main.py --source 0 --model-profile auto        # 2-Stage Cascade + Auto-MPS (default, alias: all-in-one)
python3 main.py --source 0 --model-profile accurate    # Always run Heterogeneous Ensemble (9 models)
python3 main.py --source 0 --model-profile fast        # Single ST-GCN (3.15 ms Mac ONNX CPU)
python3 main.py --source 0 --model-profile ultra-fast  # Single Skeleton Transformer (0.50 ms)
python3 main.py --source 0 --model-profile legacy-v2   # ImprovedBiLSTM v2 (fall_bilstm_v2.pt)
python3 main.py --source 0 --scene indoor              # Force lightweight indoor mode (no HeavySceneGuard)
python3 main.py --source 0 --backend pytorch --device mps
```
Một `--checkpoint <path>` tường minh luôn ghi đè `--model-profile` (khi chọn `--backend pytorch`, hệ thống tự chọn file `.pt` tương ứng của profile).

**Eager Hanoi outdoor mode (`--scene outdoor`: `yolo11m-pose 960` + `YOLOE-11L-Seg` + ROI zones):**
```bash
python3 main.py --source path/to/hanoi_street.mp4 --scene outdoor \
    --roi-config configs/hanoi_street_roi.example.json \
    --explain-hud --save-output outputs/hanoi_v4_demo.mp4
```
Mẫu ROI: [`configs/hanoi_street_roi.example.json`](configs/hanoi_street_roi.example.json) (`hazard_zones`, `safe_exit_zones`, `ignore_zones`, tọa độ chuẩn hóa `[0..1]`). *(Cũng có thể truyền `--roi-config` ngay ở chế độ mặc định `--scene auto`.)*

**RTSP IP camera / local video with annotated export:**
```bash
python3 main.py --source "rtsp://username:password@192.168.1.50:554/Streaming/Channels/101"
python3 main.py --source path/to/video.mp4 --save-output outputs/annotated.mp4 --no-display
```

**v2 vs v4 side-by-side comparison (bao gồm All-in-One `auto` & tỷ lệ Cascade Escalation %):**
```bash
python3 scripts/compare_v2_vs_v4_video.py --video path/to/video.mp4 \
    --profiles legacy-v2,auto,accurate,fast --scene auto \
    --out-json outputs/compare_v2_vs_v4.json --save-side-by-side outputs/compare_v2_vs_v4.mp4
```
In ra bảng `Time (s)`, `Eff FPS`, thời điểm cảnh báo, `Alert Breakdown` (`FALL` / `OCCLUDED_FALL` / `PIT_FALL`), độ tin cậy tối đa, số cảnh báo và **`Cascade Esc%`** cho từng profile (`--profiles all` chạy đủ `auto,accurate,fast,ultra-fast,legacy-v2`, mặc định `--scene indoor` nên truyền `--scene auto` hoặc `--scene outdoor` cho video ngoài đường, hỗ trợ `--no-fps-cap`; profile v4 chưa tải sẽ được bỏ qua kèm cảnh báo).

**Useful CLI Flags (`main.py`):**
- `--model-profile auto|accurate|fast|ultra-fast|legacy-v2|all-in-one` — Chọn mô hình (mặc định `auto`: 2-Stage Cascade + Auto-MPS)
- `--scene auto|indoor|outdoor` — Môi trường (mặc định `auto` tự thích ứng trong nhà / ngoài đường); `--roi-config`, `--env-model`, `--no-env-model`, `--disable-pit-fall`
- `--backend auto|onnx|pytorch|tensorrt` — Backend suy luận bộ phân loại (mặc định `auto`)
- `--device auto|cuda[:N]|mps|cpu` — Thiết bị suy luận (mặc định `auto`)
- `--explain-hud` — Vẽ Temporal Attention sparkline + saliency 17 khớp
- `--yolo-weights`, `--imgsz` (`64..4096`, mặc định `640`), `--det-conf` (`(0, 1)`, mặc định `0.15`), `--tracker`, `--warmup-steps` (mặc định `3`) — Tinh chỉnh YOLO / ByteTrack
- `--threshold` — Ghi đè ngưỡng quyết định `(0, 1)`; `--checkpoint` — đường dẫn checkpoint tường minh (`.pt` / `.onnx` / `.engine`)
- `--telegram-token` / `--telegram-chat-id` / `--no-telegram` — Cấu hình Telegram
- `--no-display`, `--no-fps-cap`, `--save-output outputs/annotated.mp4` — Chạy headless / tắt hạ nhịp 60→30 FPS cho file HD+ / xuất video
- Nhấn **`q`**, **`ESC`** hoặc đóng cửa sổ để thoát.

### 5. Export & Benchmark for Edge (ONNX / TensorRT)
```bash
python3 export_edge.py --checkpoint models/v4/fall_stgcn_v4_best.pt --format onnx --quantize-int8   # ONNX + INT8 (embedded metadata)
python3 export_edge.py --checkpoint models/v4/fall_v4_hetero_ensemble.onnx --format tensorrt         # TensorRT FP16 engine (--no-fp16 for FP32; TRT 8/9/10.x)
python3 benchmark_edge.py --model-profile auto --iters 200 --warmup 20                               # Benchmark All-in-One Cascade + ONNX/PyTorch
```

---

## Project Structure

```text
.
├── main.py                  # Unified All-in-One CLI (--model-profile auto, --scene auto, --explain-hud) & FallDetectionEngine
├── config.py                # Central dataclasses, MODEL_PROFILES (default 'auto'), cascade/auto-scene thresholds
├── model.py                 # ImprovedBiLSTM / ST-GCN / Transformer + safe weights_only=True loader
├── edge_runtime.py          # AdaptiveCascadeFallClassifier (Auto-MPS) + ONNX / PyTorch / TensorRT backends
├── export_edge.py           # ONNX / INT8 / TensorRT export (--no-fp16 option, TensorRT 8/9/10.x compatible)
├── benchmark_edge.py        # Classifier (--model-profile auto / ONNX / INT8 / TRT) & YOLO latency benchmark
├── explainability.py        # SHAP / Integrated Gradients / Temporal Attention / COCO-17 saliency (--model-profile, --explain-hud)
├── features.py              # Bit-exact 52-dim normalize_frame & 108-dim build_features
├── anti_adl.py              # 15 Hz resampler, apex-anchored PIT_FALL (2C rim-clipped sink), Branch 4A Crash & 3-stage Anti-ADL
├── outdoor_guard.py         # Adaptive / Hanoi Outdoor Guard: FPS-normalized stride, Rider height/tilt exit, ROI, PIT_FALL / OCCLUDED_FALL
├── stream_loader.py         # Webcam / RTSP(S) / RTMP(S) / HTTP(S) / MP4 reader (auto-reconnect, credential redaction, fast skip_frames)
├── telegram_alert.py        # Async Telegram sendPhoto worker (token redaction, retry, rollback, 60s cooldown)
├── visualizer.py            # Real-time 6-state OpenCV HUD & COCO-17 skeleton
├── bytetrack_fall.yaml      # Tuned ByteTrack config
├── fall_bilstm_v2.pt        # v2 ImprovedBiLSTM checkpoint (legacy-v2 profile & universal fallback)
├── yolo11n-pose.pt          # Tracked default YOLO11n-Pose weights (fast startup)
├── requirements.txt         # Core runtime dependencies incl. onnxruntime & lap (requirements-edge.txt for export/SHAP/v4 training)
├── configs/
│   └── hanoi_street_roi.example.json   # Example hazard / safe-exit / ignore zones
├── models/v4/               # 13 production v4 weights/metadata (~80.2 MB, gitignored) + README.md (SHA256)
├── training/                # v4 training stack: datasets, augmentations, losses, models, trainer
├── scripts/
│   └── compare_v2_vs_v4_video.py       # v2 vs v4 side-by-side comparison (incl. Cascade Esc% telemetry)
├── fall_detection_v4_train.ipynb       # v4 training notebook (Colab / Blackwell)
├── docs/
│   ├── BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md          # Full changelog & improvements guide (v2 -> v3 -> v4 All-in-One)
│   ├── GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md     # Exhaustive file-by-file & function-by-function code study guide
│   ├── V4_BENCHMARK_AND_DEPLOYMENT.md                     # Full v4 benchmark, explainability & All-in-One deployment guide
│   ├── v4_results/                                        # Benchmark JSONs, per-architecture reports & SHAP/Attention figures
│   └── KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md       # Midterm presentation script (v2 archive)
└── tests/                   # 17 test files: 618 pytest tests + 5 verify_pipeline.py suites
```

---

## Documentation

| Tài liệu | Nội dung chính |
| :--- | :--- |
| [`docs/BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md`](docs/BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md) | Tổng hợp đầy đủ mọi thay đổi, cập nhật và cải tiến từ bản cũ **v2** lên **v4 All-in-One** (dữ liệu 3→9 nguồn, ST-GCN/Transformer/Ensemble 9 models, 2-Stage Cascade + Auto-MPS, Anti-ADL 4 nhánh, tối ưu 60→30 FPS, bảo mật 24/7, kết quả định lượng). |
| [`docs/GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md`](docs/GIAI_THICH_CHI_TIET_MA_NGUON_ON_THI_VAN_DAP.md) | Cẩm nang ôn thi vấn đáp: giải thích tỉ mỉ chức năng từng file, từng class/dataclass/hàm trong toàn bộ dự án (13 module runtime, 8 file `training/`, `compare_v2_vs_v4_video.py`, cấu hình, 17 file test) + **25 câu hỏi phản biện trọng tâm**. |
| [`docs/V4_BENCHMARK_AND_DEPLOYMENT.md`](docs/V4_BENCHMARK_AND_DEPLOYMENT.md) | Báo cáo benchmark đầy đủ từ JSON thực nghiệm, biểu đồ SHAP/Attention và ma trận triển khai phần cứng. |
| [`models/v4/README.md`](models/v4/README.md) | Danh mục 13 file trọng số sản xuất v4 (`80.23 MB`), mã kiểm tra SHA256 và lệnh `rsync` khôi phục từ Google Drive. |

---

## Testing & Quality Assurance

```bash
python3 -m pytest -q tests/
python3 tests/verify_pipeline.py
```
Bộ kiểm thử tự động đạt **`618/618` test `pytest`** và **`5/5` suite `verify_pipeline.py`**: `tests/verify_pipeline.py` chạy kiểm chứng bit-exact feature parity (`0.00e+00`) và end-to-end bằng video pixel thực (rapid fall, đi bộ, nằm xuống chậm…); các bộ kiểm thử chuyên sâu cho v4 và kiểm toán toàn hệ thống nằm trong `tests/test_v4_sota_architectures.py`, `tests/test_outdoor_and_pit_fall.py`, `tests/test_v4_production_deployment.py` (tự bỏ qua các case nặng nếu chưa có `models/v4/`) và `tests/test_full_system_audit_regressions.py`.

---

## Credits
**Chuyên đề Tốt nghiệp Khoa học Dữ liệu (KHDL)**
- **Advisor:** Lê Xuân Hiền
- **Authors:** Trần Quang Vũ · Trần Quang Minh · Nguyễn Minh Quân
