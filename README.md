# Real-Time Multi-Person Fall Detection & Telegram Alert System

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv11-Pose](https://img.shields.io/badge/Pose-YOLOv11s%2Fn--Pose-0F766E)](https://docs.ultralytics.com/)
[![Tests](https://img.shields.io/badge/Pytest-505%20Passing-16A34A)](#testing--quality-assurance)

**Hệ thống Phát hiện Té ngã Đa người và Cảnh báo Thời gian thực** — End-to-end Computer Vision & Deep Learning fall detection pipeline combining **`YOLOv11-Pose`** (auto-prefers `yolo11s-pose.pt`, falls back to `yolo11n-pose.pt`) + custom **`bytetrack_fall.yaml`** multi-person tracking, a lightweight **`ImprovedBiLSTM`** temporal classifier (`432,034` parameters, `1.74 MB`, safe `weights_only=True` loader), a 3-stage kinematic **Anti-ADL False-Positive Filter**, and hardened non-blocking **Telegram photo alerts**.

---

## System Architecture

```mermaid
flowchart LR
    A["Video Source<br/>Webcam / RTSP(S) / RTMP(S) / MP4"] --> B["YOLOv11-Pose (s/n) + bytetrack_fall.yaml<br/>17 COCO Keypoints · Monotonic IDs"]
    B --> C["Per-Person Sliding Window<br/>30 steps (15 Hz adaptive, warmup=8) → 108 Features"]
    C --> D["ImprovedBiLSTM v2<br/>2L BiLSTM + Attention + MaxPool<br/>(threshold = 0.4581)"]
    D --> E["3-Stage Kinematic Anti-ADL<br/>1. Rapid Dynamics · 2. 3-Win + 3/6 Horizontal<br/>3. Occlusion (0.32) · Relink (1s) · Blur Recovery (3.5s)"]
    E -->|Confirmed Fall| F["Async Telegram Bot<br/>Annotated JPEG · Retry/Rollback · 60s Cooldown"]
```

### Key Highlights
- **Real-Time Multi-Person Tracking & Recovery:** Auto-prefers `yolo11s-pose.pt` when present locally (seamless fallback to `yolo11n-pose.pt`), runs with `det_conf = 0.15` and tuned **`bytetrack_fall.yaml`** (`track_high_thresh = 0.18`, `track_low_thresh = 0.15`, `new_track_thresh = 0.18`, `track_buffer = 45`), pre-warms GPU/MPS shaders at startup (`_pre_warmup_models`), and begins inference after `min_warmup_steps = 8` (`~0.5s` at 30 FPS; HUD shows `WARMUP x/8`) using a fractional **15.0 Hz resampler** (smooth across 8–120 FPS, fixing 18–19 FPS decimation cliffs) and a live-stream burst clock guard. Supports Webcams (`0`, with dropped-frame recovery), RTSP/RTSPS/RTMP/RTMPS/HTTP(S) IP cameras (latest-frame grabber, automatic reconnect, full userinfo & query-secret credential redaction), and local video files. Includes monotonic canonical person IDs (`300s` tombstone pruning), spatial **ByteTrack ID-switch relinking (`1.0s`)**, **bystander & calm-sleeper crossing guards**, and **blur-fall recovery** (`blur_fall_relink_seconds = 3.5s` on ID switch + `0.45–2.0s` same-ID gap recovery).
- **Scale- & Position-Invariant 108-Dim Feature Engineering:** Transforms 17 COCO keypoints per frame into 108 temporal/kinematic channels (`xy34 + confidence17 + mask17 + aspect + velocity34 + visible + mean_conf + angle + dangle + daspect`) with **bit-exact parity** (`max_abs_diff = 0.0`) between training and inference, plus adaptive low-FPS kinematics lag (`<4 FPS` safe).
- **Lightweight `ImprovedBiLSTM` Classifier:** `432,034` parameters (`1.74 MB` checkpoint), loaded securely via `torch.load(..., weights_only=True)` + `_safe_checkpoint_globals()` with NaN/Inf input sanitization, running smoothly on CUDA, Apple Silicon (`mps`, `~42 FPS` on real video), and CPU.
- **3-Stage Kinematic Anti-ADL Filter:** (1) **Rapid Dynamics** (`core_vel >= 0.085`, `hip_vel >= 0.015`, `hip_down >= 0.0085`, positive `dangle >= 0.085` or `daspect` [`damped >= 0.070`, `raw >= 0.100`]); (2) **Temporal & Post-Impact Horizontal Verification** (`>= 3` consecutive positive windows + `>= 3/6` horizontal steps, extended up to `9` while actively horizontal, with vertical thigh/shin & plank vetoes plus collinear 3D axial detection); (3) **Occlusion & Tracking Resilience** (`>= 4` valid joints at `conf >= 0.20`, `min_frame_mean_conf = 0.32`, ID relink `1.0s`, bystander/sleeper guards, blur recovery `3.5s`). Suppresses fast sitting, bending, kneeling, desk slumps, rolling chair reclines, planks/burpees, slow controlled lying down, bed roll-overs, clutter hallucinations, and upper-body webcam leans — while preserving full-body, 3D axial, wheelchair, and half-body/occluded-leg falls.
- **Hardened Non-Blocking Telegram Alerts & Resilient HUD:** Renders 6-state HUD (`WARMUP`, `NORMAL`, `OCCLUDED`, `ADL FILTERED` cyan, `VERIFYING`, `FALL DETECTED`) with right-edge label clamping and HUD width fitting (`visualizer.py`), safe headless `cv2.error` shutdown (`main.py`), and dispatches annotated JPEG snapshots on a resilient background worker with **1024-char caption cap**, **HTTP 429/5xx retry + delivery-failure cooldown rollback**, **1,000-snapshot disk retention cap**, and a thread-safe **60-second per-person cooldown**.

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

### Real-World Video Validation
- **Multi-Person Home Clip (`test2.mp4`):** Confirmed real fall on `Person #1` at `~11.87s` (`conf = 0.995`), **0 false alarms** on the nearby bystander child, running at **`~42 FPS`** on Apple Silicon (`mps`) with `yolo11s-pose.pt` + `bytetrack_fall.yaml`.
- **Top-Down Stairs OOD Clip (`test3.mp4` — Documented Limitation):** Infant in a round baby-walker tumbling down stairs under a steep top-down CCTV view. Because overhead baby-walker geometry lies outside the 3 training datasets (SAFER / Kaggle / OCCU), raw BiLSTM probability remains low (`< 0.20`) even when tracking is tightened with `--imgsz 1280 --det-conf 0.12`; addressed via domain-generalization upgrades in Weeks 10–14.

---

## Project Structure

```text
.
├── main.py                                  # Production CLI, model pre-warmup, headless-safe shutdown & FallDetectionEngine loop
├── config.py                                # Central dataclasses, hardened .env loader, auto yolo11s/n selection & Anti-ADL thresholds
├── model.py                                 # ImprovedBiLSTM (108→96, 2L BiLSTM, Attention+MaxPool) & safe weights_only=True loader
├── features.py                              # Bit-exact 52-dim normalize_frame, 108-dim build_features & adaptive low-FPS kinematics
├── anti_adl.py                              # Per-person 15 Hz resampler (warmup=8), monotonic IDs, relink/blur recovery & 3-stage Anti-ADL
├── stream_loader.py                         # Thread-safe Webcam / RTSP(S)/RTMP(S)/HTTP(S) (auto-reconnect & query redaction) / MP4 reader
├── telegram_alert.py                        # Async Telegram sendPhoto worker (429/5xx retry, rollback, 1024-char & 1000-file caps, 60s cooldown)
├── visualizer.py                            # Real-time 6-state OpenCV HUD, COCO-17 skeleton, right-edge clamp & HUD width fitting
├── bytetrack_fall.yaml                      # Tuned ByteTrack config (track_high/new=0.18, track_low=0.15, track_buffer=45)
├── fall_bilstm_v2.pt                        # Trained ImprovedBiLSTM v2 checkpoint (1.74 MB)
├── yolo11n-pose.pt                          # Tracked fallback YOLOv11n-Pose weights (6.26 MB); auto-prefers local yolo11s-pose.pt (20.37 MB, gitignored)
├── fall_detection_v2_train_clean.ipynb      # Clean Colab T4 training & evaluation notebook (with saved outputs)
├── requirements.txt                         # Runtime Python dependencies
├── .env.example                             # Template for Telegram Bot credentials
├── alerts/                                  # Local fall alert snapshots (gitignored, 1,000-file cap)
├── docs/
│   └── KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md  # Midterm presentation script & detailed notebook guide
└── tests/
    ├── conftest.py                          # Shared fixtures, biomechanical pose & real-pixel video generators
    ├── test_inference_pipeline.py           # End-to-end keypoint & video inference, multi-person & ID relink (9 tests)
    ├── test_anti_adl_edge_cases.py          # Fast sit, bend pickup, deep squat, slow lie-down & occlusion (10 tests)
    ├── test_partial_body_and_occlusion.py   # Half-body falls, cropped-leg webcam traps & wheelchair falls (55 tests)
    ├── test_adversarial_adl_and_runtime.py  # Adversarial ADL traps, bystander guard, blur relink, RTSP & visualizer stress tests (44 tests)
    ├── test_telegram_alert.py               # Mocked Telegram HTTP API, 60s cooldown, rollback & concurrency (6 tests)
    ├── test_swarm_false_positives.py        # Extended adversarial false-positive & multi-person hunting suite (62 tests)
    ├── test_swarm_missed_falls.py           # Extended missed-fall regression suite across angles, FPS, blur & multi-person (102 tests)
    ├── test_audit_false_positives.py        # Deep Anti-ADL FP audit: kneeling, desk slump, plank/burpee, noise, burst clock & S-curve boundary (63 tests)
    ├── test_audit_missed_falls.py           # Deep FN audit: elevated 3D axial CCTV, same-ID/noisy blur recovery, 18–19 FPS & recovery re-arm (83 tests)
    ├── test_audit_pipeline_runtime.py       # Runtime/security audit: weights_only RCE, URL secrets, <4 FPS, Telegram retry/race & visualizer (71 tests)
    └── verify_pipeline.py                   # Automated 5-stage bit-exact feature parity & end-to-end verification suite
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
- `--yolo-weights yolo11s-pose.pt` — Select YOLOv11-Pose weights (default: auto-prefers `yolo11s-pose.pt`, falls back to `yolo11n-pose.pt`)
- `--imgsz 640` — YOLO inference resolution in pixels (default: `640`; e.g., `960`–`1280` for wide/distant scenes)
- `--det-conf 0.15` — YOLO detection confidence floor (default: `0.15` to enable ByteTrack 2nd-stage low-score recovery)
- `--tracker bytetrack_fall.yaml` — Tracker YAML config path (default: `bytetrack_fall.yaml`, fallback `bytetrack.yaml`)
- `--warmup-steps 8` — Minimum strided steps before BiLSTM inference starts (default: `8` ≈ `0.5s` at 30 FPS; HUD shows `WARMUP x/8`)
- `--device auto|cuda|mps|cpu` — Select inference device (default: `auto`)
- `--threshold 0.4581` — Override BiLSTM probability threshold (`(0, 1)`)
- `--checkpoint fall_bilstm_v2.pt` — Path to BiLSTM checkpoint
- `--telegram-token` / `--telegram-chat-id` — Override Telegram credentials from `.env`
- `--no-telegram` — Disable Telegram alerts
- `--no-display` — Run headless without OpenCV GUI window
- `--save-output outputs/annotated.mp4` — Export annotated `.mp4` video
- Press **`q`**, **`ESC`**, or close the window to exit cleanly.

---

## Testing & Quality Assurance

Run the full **505-case `pytest` suite** across 10 test modules (requires `pip install pytest`):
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
