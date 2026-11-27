# Real-Time Multi-Person Fall Detection & Telegram Alert System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11-Pose](https://img.shields.io/badge/Pose-YOLOv11n--Pose-0F766E)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/Pytest-119%20Passing-16A34A)](#testing--quality-assurance)

**Hệ thống Phát hiện Té ngã Đa người và Cảnh báo Thời gian thực** — End-to-end Computer Vision & Deep Learning fall detection pipeline combining **`YOLOv11n-Pose`** multi-person tracking, a lightweight **`ImprovedBiLSTM`** temporal classifier (`~432K` parameters, `1.74 MB`), a 3-stage kinematic **Anti-ADL False-Positive Filter**, and non-blocking **Telegram photo alerts**.

---

## System Architecture

```mermaid
flowchart LR
    A["Video Source<br/>Webcam / RTSP / MP4"] --> B["YOLOv11n-Pose + ByteTrack<br/>17 COCO Keypoints & ID Relink"]
    B --> C["Per-Person Sliding Window<br/>30 steps (stride=2) → 108 Features"]
    C --> D["ImprovedBiLSTM v2<br/>2L BiLSTM + Attention + MaxPool<br/>(threshold = 0.4581)"]
    D --> E["3-Stage Kinematic Anti-ADL<br/>Rapid Dynamics · Horizontal Verify · Occlusion Guard"]
    E -->|Confirmed Fall| F["Async Telegram Bot<br/>Annotated JPEG + 60s Cooldown"]
```

### Key Highlights
- **Real-Time Multi-Person Tracking:** Supports Webcams (`0`), RTSP/RTMP/HTTP IP cameras (with background latest-frame grabber, automatic reconnect, and credential redaction), and local video files. Includes spatial **ByteTrack ID-switch relinking** when a sudden standing-to-horizontal fall breaks IoU tracking.
- **Scale- & Position-Invariant 108-Dim Feature Engineering:** Transforms 17 COCO keypoints per frame into 108 temporal/kinematic channels (`xy34 + conf17 + mask17 + aspect + velocity34 + visible + mean_conf + torso_angle + dangle + daspect`) with **bit-exact parity** (`max_abs_diff = 0.0`) between training and inference.
- **Lightweight `ImprovedBiLSTM` Classifier:** `432,034` parameters (`1.74 MB` checkpoint), running smoothly on CUDA, Apple Silicon (`mps`), and CPU.
- **3-Stage Kinematic Anti-ADL Filter:** Suppresses real-world false alarms from fast sitting, bending to pick up objects, kneeling/tying shoelaces, reclining chairs, slow controlled lying down, bed roll-overs, heavy occlusion (`conf < 0.20`), and upper-body-only webcam leans — while preserving true full-body, axial, wheelchair, and half-body/occluded-leg falls.
- **Non-Blocking Telegram Alerts:** Dispatches annotated JPEG snapshots, confidence scores, posture angles, and timestamps on a dedicated background worker thread with a thread-safe **60-second per-person cooldown**.

---

## Dataset & Model Performance

Trained on **298,140 sliding windows** (`30 steps × 108 features`, `stride = 2`) merged from 3 complementary datasets and split using **5-fold `StratifiedGroupKFold` (`seed = 42`)** by video group to eliminate data leakage:

| Dataset | Windows | Share | Fall Windows | Video Groups | Characteristics |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SAFER-Activities** (Normal + Wheelchair) | 287,474 | 96.42% | 15,401 | 79 | Long multi-camera sequences (`mean_vis = 0.963`) |
| **Kaggle Fall-Video** | 6,959 | 2.33% | 3,127 | 6,959 | Balanced Fall/No_Fall clips (`mean_vis = 0.945`) |
| **OCCU** (Heavy Occlusion) | 3,707 | 1.24% | 399 | 60 | Heavy furniture/body occlusion (`mean_vis = 0.713`) |
| **Total** | **298,140** | **99.99%\*** | **18,927** | **7,098** | **Train+Val: 228,971 \| Test: 69,169 (1,417 videos)** |

*\*Sum is 99.99% due to 2-decimal rounding.*

### Quantitative Test Results (`fall_bilstm_v2.pt`, `threshold = 0.4581` via F2-Score, best epoch `11/19`)

| Evaluation Set | PR-AUC | ROC-AUC | Recall | Precision | F1-Score | Event Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Internal Test Overall** (`69,169` windows) | **0.8875** | **0.9838** | **87.66%** | **71.18%** | **78.56%** | **97.70%** |
| ↳ Kaggle | 0.9814 | 0.9846 | 97.62% | 85.99% | 91.44% | 97.62% |
| ↳ OCCU (Occluded) | 0.9610 | 0.9957 | 95.06% | 67.54% | 78.97% | 100.0% |
| ↳ SAFER (In-Lab) | 0.8637 | 0.9818 | 85.73% | 68.88% | 76.38% | 100.0% |
| **SAFER Non-Lab (OOD)** (`30` external videos) | 0.4594 | 0.9008 | 76.61% | 23.45% | 35.90% | 100.0% |

- **Confusion Matrix (Internal Test):** `TN = 63,394`, `FP = 1,513`, `FN = 526`, `TP = 3,736` (Window-level **FPR = 2.33%**).
- **Occlusion Robustness (Recall by Visibility):** `< 0.35` (`n = 781`): **90.91%** · `0.35–0.65` (`n = 1,191`): **91.38%** · `≥ 0.65` (`n = 67,197`): **87.59%**.
- **OOD Insight:** Raw window-level Precision drops under non-lab domain shift (`23.45%`) despite **100% Event Recall** — directly motivating our 3-stage kinematic **Anti-ADL** post-processing filter and Week 10–14 model upgrades.

---

## Project Structure

```text
.
├── main.py                                  # Production CLI & FallDetectionEngine real-time loop
├── config.py                                # Central dataclasses, .env loader & Anti-ADL thresholds
├── model.py                                 # ImprovedBiLSTM (108→96, 2L BiLSTM, Attention+MaxPool) & loader
├── features.py                              # Bit-exact 52-dim normalize_frame, 108-dim build_features & kinematics
├── anti_adl.py                              # Per-person sliding window, ByteTrack ID relink & 3-stage Anti-ADL filter
├── stream_loader.py                         # Thread-safe Webcam / RTSP (auto-reconnect) / MP4 frame reader
├── telegram_alert.py                        # Async Telegram sendPhoto worker with 60s per-person cooldown
├── visualizer.py                            # Real-time OpenCV HUD, COCO-17 skeleton & fall alert overlay
├── fall_bilstm_v2.pt                        # Trained ImprovedBiLSTM v2 checkpoint (1.74 MB)
├── yolo11n-pose.pt                          # Ultralytics YOLOv11n-Pose weights (6.26 MB)
├── fall_detection_v2_train_clean.ipynb      # Clean Colab T4 training & evaluation notebook (with saved outputs)
├── requirements.txt                         # Runtime Python dependencies
├── .env.example                             # Template for Telegram Bot credentials
├── alerts/                                  # Local fall alert snapshots (gitignored)
├── docs/
│   └── KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md  # Midterm presentation script & detailed notebook guide
└── tests/
    ├── conftest.py                          # Shared fixtures, biomechanical pose & real-pixel video generators
    ├── test_inference_pipeline.py           # End-to-end keypoint & video inference, multi-person & ID relink
    ├── test_anti_adl_edge_cases.py          # Fast sit, bend pickup, deep squat, slow lie-down & occlusion
    ├── test_partial_body_and_occlusion.py   # Half-body falls, cropped-leg webcam traps & wheelchair falls
    ├── test_adversarial_adl_and_runtime.py  # Bed roll-over, kneeling, recliner, RTSP/stream & visualizer stress tests
    ├── test_telegram_alert.py               # Mocked Telegram HTTP API, 60s cooldown, rollback & concurrency
    └── verify_pipeline.py                   # Automated 5-stage feature parity & end-to-end verification suite
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Telegram Credentials (Optional)
Copy `.env.example` to `.env` and add your Telegram Bot Token (from `@BotFather`) and Chat ID:
```bash
cp .env.example .env
```
Edit `.env`:
```env
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=your_chat_id_here
```
> **Note:** Open your bot in Telegram and send `/start` at least once before running. Never commit `.env` to Git. If `.env` is not configured, the system runs cleanly in dry-run mode and still saves local snapshots under `alerts/`.

### 3. Run the System

**Webcam (Default):**
```bash
python3 main.py --source 0
```

**RTSP IP Camera Stream:**
```bash
python3 main.py --source "rtsp://username:password@192.168.1.50:554/Streaming/Channels/101"
```

**Local Video File with Annotated MP4 Export (Headless optional):**
```bash
python3 main.py --source path/to/video.mp4 --save-output outputs/annotated.mp4 --no-display
```

**Useful CLI Flags:**
- `--device auto|cuda|mps|cpu` — Select inference device (default: `auto`)
- `--threshold 0.4581` — Override BiLSTM probability threshold (`(0, 1)`)
- `--no-telegram` — Disable Telegram alerts
- `--no-display` — Run headless without OpenCV GUI window
- Press **`q`**, **`ESC`**, or close the window to exit cleanly.

---

## Testing & Quality Assurance

Run the full **119-case `pytest` suite** (requires `pip install pytest`):
```bash
python3 -m pytest -v tests/
```

Run the standalone **5-stage bit-exact parity & real-pixel verification script**:
```bash
python3 tests/verify_pipeline.py
```

---

## Roadmap (Weeks 10–14)
- **Architecture Upgrade:** Benchmark **ST-GCN / Skeleton Transformer** alongside ML baselines across multiple seeds on the same `StratifiedGroupKFold` split.
- **OOD Precision Improvement:** Apply **Focal Loss + Hard Negative Mining**, source-balanced sampling, and camera-angle/speed augmentations (target: OOD Precision `> 50%`).
- **Explainability & Edge Optimization:** Add Attention / SHAP visualizations and export to **ONNX / TensorRT** for low-latency edge deployment.

---

## Credits
**Chuyên đề Tốt nghiệp Khoa học Dữ liệu (KHDL)**
- **Advisor:** Lê Xuân Hiền
- **Authors:** Trần Quang Vũ · Trần Quang Minh · Nguyễn Minh Quân
