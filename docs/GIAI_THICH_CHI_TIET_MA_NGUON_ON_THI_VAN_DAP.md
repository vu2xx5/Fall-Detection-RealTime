# Giải Thích Chi Tiết Toàn Bộ Mã Nguồn Hệ Thống Fall Detection v4 — Cẩm Nang Ôn Thi Vấn Đáp

> **Mục tiêu tài liệu:** Giúp bạn hiểu thấu đáo **từng file, từng class, từng dataclass và từng hàm** trong toàn bộ dự án *Real-Time Multi-Person Fall Detection v4 All-in-One* — bao gồm: file đó sinh ra để làm gì, nhận đầu vào gì, trả ra gì, dùng công thức/thuật toán nào, và tại sao phải viết như vậy để tự tin trả lời mọi câu hỏi vặn xoáy của hội đồng vấn đáp.
>
> - **Tài liệu đối chiếu các thay đổi so với bản cũ v2:** [`BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md`](BAO_CAO_THAY_DOI_VA_CAI_TIEN_V2_DEN_V4.md)
> - **Số liệu benchmark & triển khai:** [`V4_BENCHMARK_AND_DEPLOYMENT.md`](V4_BENCHMARK_AND_DEPLOYMENT.md)
> - **Tổng quan dự án:** [`README.md`](../README.md)

---

## Cách dùng tài liệu này để ôn thi nhanh (3 bước)

1. **Nắm xương sống (15 phút):** Đọc [Phần 1](#1-bản-đồ-kiến-trúc--hành-trình-của-1-khung-hình-video) để thuộc lòng luồng đi của 1 khung hình qua các file.
2. **Học sâu từng module lõi (60 phút):** Đọc [Phần 2](#2-giải-thích-chi-tiết-13-module-runtime-lõi) và [Phần 3](#3-giải-thích-chi-tiết-gói-huấn-luyện-training--notebook-v4), tập trung vào 5 "trái tim" thường bị hỏi nhất: `features.py`, `model.py`, `edge_runtime.py`, `anti_adl.py`, `outdoor_guard.py` và `training/losses.py`.
3. **Luyện trả lời phản biện (30 phút):** Ôn kỹ [Phần 5 — 25 câu hỏi vấn đáp trọng tâm](#5-bộ-25-câu-hỏi-vấn-đáp-trọng-tâm--gợi-ý-trả-lời) (mỗi câu đã gắn sẵn tên file & tên hàm để bạn mở thẳng code chứng minh).

---

## Mục Lục

1. [Bản đồ Kiến trúc & Hành trình của 1 Khung hình Video](#1-bản-đồ-kiến-trúc--hành-trình-của-1-khung-hình-video)
2. [Giải thích Chi tiết 13 Module Runtime Lõi](#2-giải-thích-chi-tiết-13-module-runtime-lõi)
   - [2.1 `config.py` (481 dòng) — Trung tâm Cấu hình & Model Profiles](#21-configpy-481-dòng--trung-tâm-cấu-hình--model-profiles)
   - [2.2 `features.py` (999 dòng) — Chuẩn hóa 52-D, Đặc trưng 108-D & Động học Cửa sổ](#22-featurespy-999-dòng--chuẩn-hóa-52-d-đặc-trưng-108-d--động-học-cửa-sổ)
   - [2.3 `model.py` (1.021 dòng) — 3 Kiến trúc Deep Learning & Safe PyTorch Loader](#23-modelpy-1021-dòng--3-kiến-trúc-deep-learning--safe-pytorch-loader)
   - [2.4 `edge_runtime.py` (1.242 dòng) — ONNX, TensorRT & 2-Stage Adaptive Cascade + Auto-MPS](#24-edge_runtimepy-1242-dòng--onnx-tensorrt--2-stage-adaptive-cascade--auto-mps)
   - [2.5 `anti_adl.py` (3.504 dòng) — Máy Trạng thái Đa người, Anti-ADL 3 Tầng & 4 Nhánh Phát hiện](#25-anti_adlpy-3504-dòng--máy-trạng-thái-đa-người-anti-adl-3-tầng--4-nhánh-phát-hiện)
   - [2.6 `outdoor_guard.py` (1.331 dòng) — HeavySceneGuard, ROI, Clutter Filter & Ảnh Cứu hộ](#26-outdoor_guardpy-1331-dòng--heavysceneguard-roi-clutter-filter--ảnh-cứu-hộ)
   - [2.7 `main.py` (1.333 dòng) — Nhạc trưởng `FallDetectionEngine` & CLI](#27-mainpy-1333-dòng--nhạc-trưởng-falldetectionengine--cli)
   - [2.8 `stream_loader.py` (550 dòng) — Đọc Webcam / RTSP / MP4, Reconnect & Redaction](#28-stream_loaderpy-550-dòng--đọc-webcam--rtsp--mp4-reconnect--redaction)
   - [2.9 `telegram_alert.py` (686 dòng) — Cảnh báo Telegram Bất đồng bộ, Retry & Cooldown 60s](#29-telegram_alertpy-686-dòng--cảnh-báo-telegram-bất-đồng-bộ-retry--cooldown-60s)
   - [2.10 `visualizer.py` (673 dòng) — Vẽ HUD 6 Trạng thái, Skeleton, Sparkline & 4K Scaling](#210-visualizerpy-673-dòng--vẽ-hud-6-trạng-thái-skeleton-sparkline--4k-scaling)
   - [2.11 `export_edge.py` (509 dòng) — Xuất ONNX FP32/INT8 & TensorRT FP16/FP32](#211-export_edgepy-509-dòng--xuất-onnx-fp32int8--tensorrt-fp16fp32)
   - [2.12 `benchmark_edge.py` (426 dòng) — Đo Độ trễ, Thông lượng & Sai số Số học](#212-benchmark_edgepy-426-dòng--đo-độ-trễ-thông-lượng--sai-số-số-học)
   - [2.13 `explainability.py` (911 dòng) — SHAP, Integrated Gradients & Phân tích Lỗi Offline](#213-explainabilitypy-911-dòng--shap-integrated-gradients--phân-tích-lỗi-offline)
3. [Giải thích Chi tiết Gói Huấn luyện `training/` & Notebook v4](#3-giải-thích-chi-tiết-gói-huấn-luyện-training--notebook-v4)
4. [Công cụ So sánh, File Cấu hình & Hệ thống Kiểm thử `tests/`](#4-công-cụ-so-sánh-file-cấu-hình--hệ-thống-kiểm-thử-tests)
5. [Bộ 25 Câu Hỏi Vấn Đáp Trọng Tâm & Gợi Ý Trả Lời](#5-bộ-25-câu-hỏi-vấn-đáp-trọng-tâm--gợi-ý-trả-lời)

---

## 1. Bản đồ Kiến trúc & Hành trình của 1 Khung hình Video

### 1.1. Sơ đồ kết nối giữa các file trong hệ thống

```mermaid
flowchart TB
    CLI["main.py<br/>parse_args() -> SystemConfig"] --> CFG["config.py<br/>Dataclasses + resolve_default_checkpoint()"]
    CLI --> ENG["main.py<br/>FallDetectionEngine"]

    ENG --> SL["stream_loader.py<br/>VideoStreamReader (Webcam/RTSP/MP4)"]
    ENG --> OG["outdoor_guard.py<br/>HeavySceneGuard + ROIZoneManager<br/>+ PreEventFrameBuffer + Clutter Filter"]
    ENG --> ER["edge_runtime.py<br/>AdaptiveCascadeFallClassifier<br/>(ONNX / PyTorch / TensorRT / Auto-MPS)"]
    ER --> MD["model.py<br/>ImprovedBiLSTM · STGCNFallNet<br/>SkeletonTransformerFallNet · Safe Loader"]
    ENG --> ADL["anti_adl.py<br/>MultiPersonFallTracker (4 Nhánh)"]
    ADL --> FT["features.py<br/>normalize_frame(52) · build_features(108)<br/>extract_frame_sample() · compute_window_kinematics()"]
    ADL --> ER
    ADL <--> OG
    ENG --> VIZ["visualizer.py<br/>render_frame_overlay() (HUD 4K + Explain-HUD)"]
    ENG --> TG["telegram_alert.py<br/>TelegramAlertService (Async Worker + Cooldown 60s)"]
```

### 1.2. Hành trình chính xác của 1 khung hình (`frame`) trong `FallDetectionEngine.run()`

Khi câu hỏi vấn đáp là **"Hãy mô tả luồng dữ liệu đi qua các file từ lúc đọc ảnh camera tới lúc gửi Telegram"**, bạn trả lời đúng 8 bước sau:

1. **Đọc khung hình (`stream_loader.py` → `VideoStreamReader.read()`):** Nếu là file HD+ 60 FPS, `main.py` gọi `stream.skip_frames(1)` (`cap.grab()` không giải mã màu) để hạ nhịp xuống `~30 FPS` mà vẫn tính đồng hồ vật lý chính xác `stream_clock = raw_frame_idx / fps`. Nếu là RTSP, thread nền `RTSPFrameGrabber` luôn giữ khung mới nhất để tránh trễ buffer.
2. **Lưu ảnh trước tai nạn & quét cảnh (`outdoor_guard.py`):**
   - `PreEventFrameBuffer.record(frame, stream_clock)` lưu mẫu ở `5 Hz` trong vòng đệm `3.5s`.
   - `HeavySceneGuard.update_from_frame(frame, stream_clock)` chạy phân vùng vật cản (`vehicle`, `two_wheeler`, `static_furniture`, `animal`, `hazard`) theo stride chuẩn hóa FPS; `_update_auto_scene_state()` tự bật/tắt `[auto:indoor]` ↔ `[auto:outdoor]`.
3. **Phát hiện 17 khớp xương & bám vết đa người (`main.py` → `_extract_tracked_poses()`):** Chạy `YOLO11-Pose` + `ByteTrack` (`bytetrack_fall.yaml`, `persist=True`) trả về `(track_ids, bboxes_xyxy, keypoints_17x3)`. Trên camera `≥ 1920px` ở chế độ `auto`, `_maybe_upgrade_auto_hd_pose()` tự nâng lên `yolo11m-pose.pt @ 960px`.
4. **Lọc nhiễu ngoại cảnh (`outdoor_guard.py` → `filter_outdoor_clutter_detections()`):** Khi ngoài trời hoặc có ROI, loại ngay hộp `< 24px`, hộp nằm trong `ignore_zones`, chó mèo bị YOLO-Pose nhận nhầm, và khung xương suy biến (cột/cây).
5. **Trích xuất hình học & Quản lý Track (`anti_adl.py` + `features.py`):** `MultiPersonFallTracker.process_detections()` gọi `extract_frame_sample()` cho từng người → nối lại ID bị đứt (`_try_relink_switched_track`) → ghi điểm quỹ đạo tốc độ gốc (`_record_plunge_point`) → cập nhật vận tốc tiếp cận (`_update_approach_kinematics`) → áp dụng bộ lọc người lái xe máy không phá hủy lịch sử (`is_active_two_wheeler_rider`) → lấy mẫu đúng nhịp **15.0 Hz** vào bộ đệm trượt 30 bước.
6. **Suy luận AI hàng loạt 2 tầng (`edge_runtime.py` + `model.py`):** Gom toàn bộ người đến lượt thành 1 batch `(B, 30, 52)` → `build_features()` ra `(B, 30, 108)` → `standardize_features()` → `AdaptiveCascadeFallClassifier.predict_with_explanation()` chạy **Stage 1 ST-GCN (`~3.15 ms`)**, ai có `p >= 0.20` mới đẩy sang **Stage 2 Ensemble 9 models** (và tự dùng **PyTorch MPS** nếu `≥ 3` người cùng vượt gate).
7. **Ra quyết định 4 Nhánh (`anti_adl.py`):**
   - **Nhánh 1:** `_update_track_decision()` chạy Anti-ADL 3 tầng (động học nhanh → `3` cửa sổ dương liên tiếp → `≥ 3/6` bước nằm ngang sau va chạm).
   - **Nhánh 4A:** `_evaluate_crash_collapse()` kiểm 6 cổng vật lý cho va chạm tốc độ cao sụp xuống đường.
   - **Nhánh 2 (`PIT_FALL`) & Nhánh 3 (`OCCLUDED_FALL`) & 4A mất dấu:** `_evaluate_vanished_tracks()` đánh giá các người vừa biến mất.
8. **Hiển thị HUD & Gửi cảnh báo Telegram (`visualizer.py` + `telegram_alert.py`):** `render_frame_overlay()` vẽ 5 lớp HUD (chỉ vẽ khi cần hiển thị/ghi hình/có fall). Nếu có sự kiện `FallConfirmationEvent`, `PIT_FALL`/`OCCLUDED_FALL` được ghép ảnh đôi BEFORE/NOW bằng `compose_rescue_snapshot()`, rồi `TelegramAlertService.trigger_alert()` nén JPEG ngay, khóa cooldown 60s/người và đẩy vào hàng đợi để worker thread gửi HTTP POST bất đồng bộ không làm khựng khung hình.

---

## 2. Giải thích Chi tiết 13 Module Runtime Lõi

### 2.1 `config.py` (481 dòng) — Trung tâm Cấu hình & Model Profiles

**Vai trò:** Nguồn cấu hình duy nhất (*single source of truth*) cho toàn bộ hệ thống. Khi import, module tự đọc file `.env` cục bộ, khai báo bản đồ 5 profile mô hình (`MODEL_PROFILES`), cơ chế tự chọn file trọng số theo backend và đóng gói toàn bộ siêu tham số thành 8 `@dataclass`.

#### Hằng số quan trọng
- `PROJECT_DIR`: đường dẫn tuyệt đối thư mục gốc dự án.
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`: đọc từ biến môi trường (mặc định chuỗi placeholder để chạy dry-run an toàn).
- `LEGACY_V2_CHECKPOINT_PATH`: `fall_bilstm_v2.pt` (luôn có sẵn trong Git làm fallback toàn cục).
- `DEFAULT_MODEL_PROFILE = "auto"` và `MODEL_PROFILE_ALIASES = {"all-in-one": "auto"}`.
- `MODEL_PROFILES`: ánh xạ 5 profile (`auto`, `accurate`, `fast`, `ultra-fast`, `legacy-v2`) tới danh sách đường dẫn ứng viên `.onnx` / `.pt` trong `models/v4/` và fallback cuối cùng là `fall_bilstm_v2.pt`.
- `_BACKEND_SUFFIX_PREFERENCE`: thứ tự đuôi file ưu tiên theo backend (`auto/onnx`: `.onnx → .pt`; `pytorch`: `.pt`; `tensorrt`: `.engine → .trt → .plan → .onnx`).
- `YOLO_POSE_WEIGHTS`: ưu tiên `yolo11s-pose.pt` nếu có cục bộ, ngược lại `yolo11n-pose.pt`.
- `TRACKER_CONFIG_PATH`: ưu tiên `bytetrack_fall.yaml` nếu có, ngược lại `"bytetrack.yaml"`.

#### Các hàm trong `config.py`
| Hàm | Tham số → Trả về | Nhiệm vụ & Chi tiết xử lý |
| :--- | :--- | :--- |
| `_parse_dotenv_value(raw_val)` | `str → str` | Phân tích giá trị trong `.env`: giữ nguyên ký tự `#` nằm trong dấu nháy đơn/kép, chỉ cắt inline comment có khoảng trắng trước `#` (`\s+#`) để không làm hỏng token chứa `#`. |
| `_load_dotenv(env_path)` | `Path → None` | Đọc `.env` bằng `utf-8-sig` (tự lột Windows UTF-8 BOM `\ufeff`), hỗ trợ tiền tố `export `, dùng `os.environ.setdefault()` nên **không bao giờ ghi đè** biến môi trường hệ thống. |
| `_onnxruntime_available()` | `() → bool` | Kiểm tra gói `onnxruntime` có được cài không (`importlib.util.find_spec`). |
| `resolve_default_checkpoint(profile, backend, base_dir)` | `(str, str, Path\|None) → str` | Chọn đường dẫn checkpoint chuẩn theo profile & backend: (1) Nếu `backend="auto"` mà thiếu `onnxruntime` thì tự bỏ `.onnx` chỉ lấy `.pt`; (2) Duyệt ưu tiên đuôi file trong `models/v4/`; (3) Không thấy thì lùi về `legacy_candidates` (`fall_bilstm_v2.pt`); (4) Cuối cùng trả đường dẫn ứng viên cuối để không crash lúc import. |

#### 8 Dataclass cấu hình
1. **`PoseTrackingConfig`:** cấu hình YOLO (`yolo_weights`, `tracker_config`, `det_conf=0.15`, `det_iou=0.50`, `imgsz=640`), ngưỡng chất lượng khớp (`min_keypoint_conf=0.20`, `min_frame_mean_conf=0.32`, `min_valid_keypoints=4`), và thời gian sống/nối ID (`max_lost_seconds=4.0`, `id_switch_relink_seconds=1.0`, `blur_fall_relink_seconds=3.5`).
2. **`BiLSTMConfig`:** `checkpoint_path`, `model_profile="auto"`, `backend="auto"`, các trường `override_*`, `min_warmup_steps=3` (~0.13s), `cascade_gate_threshold=0.20`, `mps_batch_threshold=3`.
3. **`AntiADLConfig`:** 20 ngưỡng vật lý Anti-ADL (tốc độ lõi `0.085`, tốc độ góc thân `0.085`, tốc độ aspect damped `0.070`/raw `0.100`, trí nhớ xung `2.0s`, `3` cửa sổ dương liên tiếp, `≥ 3/6` bước nằm ngang, ngưỡng tư thế ngang/chân đứng/co rút phối cảnh `0.55`, tốc độ hông `0.015`/`0.0085`, phục hồi `8` bước đứng, giữ hiển thị tối thiểu `4.0s`).
4. **`PitFallConfig`:** 35 ngưỡng cho **Nhánh 2 (`PIT_FALL`)**, **Nhánh 3A/3B (`OCCLUDED_FALL`)** và **Nhánh 4A (`crash_collapse_*`)** cộng `border_exit_margin_ratio=0.04`, `marker_display_seconds=8.0`.
5. **`OutdoorConfig`:** `scene_mode="auto"`, danh sách trọng số phân vùng (`yoloe-11l-seg.pt`, `yolo11l-seg.pt`, `yolo11s-seg.pt`), stride & tần suất chuẩn hóa (`5.0 Hz` active / `1.5 Hz` probe, `auto_outdoor_hold_seconds=10.0`), cấu hình Auto-HD (`auto_hd_pose_min_width=1920`, `yolo11m-pose.pt @ 960`, `det_conf=0.22`), `min_person_height_px=24.0`, `roi_config_path`, và vòng đệm trước tai nạn (`3.5s` ở `5.0 Hz`).
6. **`TelegramConfig`:** `bot_token`, `chat_id`, `enabled=True`, `cooldown_seconds=60.0`, `request_timeout_seconds=10.0`, `max_queue_size=32`, `jpeg_quality=90`, `save_snapshots_dir="alerts"`.
7. **`DisplayConfig`:** `show_window=True`, `window_name`, `save_output_path`, `draw_skeleton=True`, `explain_hud=False`, `max_display_width=1280`, hạ nhịp file cục bộ HD+ (`target_file_max_fps=32.0`, `min_fps_cap_width=1280`, `disable_fps_cap=False`), reconnect RTSP (`2.0s`, `30` lần).
8. **`SystemConfig`:** Gom tất cả 7 dataclass trên + `source`, `device`, và property **`source_label`** (hiển thị `"Webcam #N"`, tự che credential nếu là URL mạng, hoặc tên file video).

---

### 2.2 `features.py` (999 dòng) — Chuẩn hóa 52-D, Đặc trưng 108-D & Động học Cửa sổ

**Vai trò:** Đảm bảo **khớp bit-for-bit (`max_abs_diff = 0.0`)** giữa quy trình trích xuất đặc trưng lúc huấn luyện và suy luận thời gian thực, đồng thời tính toàn bộ hình học khung hình (`FramePoseSample`) và động học chống nhiễu (`WindowKinematics`) cho Anti-ADL.

#### Hằng số & Schema 108 chiều
- `RAW_DIM = 52`, `FEATURE_DIM = 108`.
- `CORE_KEYPOINT_INDICES = (0, 5, 6, 11, 12)` (Mũi, 2 Vai, 2 Hông); `TORSO_KEYPOINT_INDICES = (5, 6, 11, 12)`.

**Bản đồ chỉ số chính xác của vector 108 chiều (`build_features`):**
| Chỉ số kênh | Số chiều | Tên đặc trưng | Công thức toán học |
| :---: | :---: | :--- | :--- |
| `[0:34]` | 34 | `xy` chuẩn hóa | 17 khớp × `(x_norm, y_norm)` trong `[0, 1]` theo tight bbox của người |
| `[34:51]` | 17 | `confidence` | Độ tin cậy `c_i` của 17 khớp (gán `0` nếu không hợp lệ) |
| `[51:68]` | 17 | `vis_mask` | Mặt nạ nhị phân `1.0` nếu `conf >= 0.20`, ngược lại `0.0` |
| `[68:69]` | 1 | `aspect` | Tỷ lệ khung bao tight bbox `clip(w / h, 0, 5)` |
| `[69:103]` | 34 | `velocity` | Đạo hàm sai phân `xy[t] - xy[t-1]` (bước `t=0` bằng `0`) |
| `[103:104]` | 1 | `visible` | Tỷ lệ khớp nhìn thấy `mean(mask)` trong `[0, 1]` |
| `[104:105]` | 1 | `mean_conf` | Độ tin cậy trung bình trên các khớp hợp lệ `sum(conf*mask)/max(sum(mask), 1)` |
| `[105:106]` | 1 | `torso_angle` | `atan2(|(S_x - H_x)*aspect|, H_y - S_y) * ok` (`0` = đứng thẳng, `π/2` = nằm ngang) |
| `[106:107]` | 1 | `dangle` | Tốc độ xoay thân `torso_angle[t] - torso_angle[t-1]` |
| `[107:108]` | 1 | `daspect` | Tốc độ mở rộng khung bao `aspect[t] - aspect[t-1]` |

> **Mẹo vấn đáp:** Tại sao công thức `torso_angle` phải nhân `dx = (S_x - H_x)` với `aspect = w/h`? Vì `S_x, H_x` đã chia cho `w` còn `S_y, H_y` đã chia cho `h`; nhân lại `aspect = w/h` sẽ triệt tiêu `w` và khôi phục đúng tỷ lệ hình học pixel thực $\Delta x_{\text{px}} / \Delta y_{\text{px}}$!

#### 2 Dataclass quan trọng
- **`FramePoseSample` (34 trường, `frozen=True`):** Lưu `raw_52`, `kpts_px (17,3)`, `valid_mask`, `valid_count`, `mean_conf_all`, `mean_conf_valid`, `w_px`, `h_px`, `scale_px = max(w, h)`, `aspect`, `is_noisy_or_occluded`, `timestamp_mono`, các góc/tỷ lệ chiều dọc của từng đoạn cơ thể (`torso_*`, `leg_*`, `thigh_*`, `shin_*`, `head_sh_*`, `sh_line_*`, `head_below_sh_ratio`) và cờ **`is_plank_arm_propped`**.
- **`WindowKinematics` (24 trường, `frozen=True`):** Gồm nhóm cực đại toàn cửa sổ (`max_core_velocity`, `max_downward_velocity`, `max_torso_angle_rate`, `max_raw_aspect_rate`, `max_damped_aspect_rate`), hình học hiện tại (`curr_*`), và nhóm đuôi gần nhất `recent_tail_steps=5` (`recent_core_velocity`, `recent_downward_velocity`, `recent_hip_ok/velocity/downward_velocity`, `recent_ankle_*`, `recent_shoulder_downward_velocity`, `recent_abs_torso_angle_change`, `recent_abs_aspect_change`, `had_non_horizontal_prior`).

#### Các hàm trong `features.py`
| Hàm | Nhiệm vụ & Chi tiết kỹ thuật quan trọng |
| :--- | :--- |
| `_coerce_kpts_17x3(kpts)` | Ép an toàn đầu vào về `(17, 3) float32`; trả `None` nếu sai định dạng/thiếu phần tử. |
| `normalize_frame(kpts, min_conf=0.20)` | Tạo vector **52 chiều**: lọc khớp hợp lệ (`c >= 0.20, x > 0, y > 0, finite`); cần `≥ 2` khớp; chuẩn hóa về `[0, 1]` theo tight bbox của chính các khớp hợp lệ (bất biến vị trí và khoảng cách camera); nối `aspect = clip(w/h, 0, 5)` ở chỉ số `51`. |
| `build_features(raw, min_conf=0.20)` | Biến đổi `(T, 52)` hoặc `(N, T, 52)` thành `(..., 108)` theo đúng bảng 108 chiều trên (khử NaN/Inf trước khi tính). |
| `standardize_features(features, mean, std)` | Tính `(x - mean) / std` dạng `float32`, tự gán `std=1` nếu `std==0` hoặc không hữu hạn. |
| `_matched_segment_pair(pts, valid_mask, la, ra, lb, rb)` | **Khử sai số góc chéo (diagonal bias):** Nếu đủ 4 khớp thì lấy trung điểm 2 bên; nếu chỉ thấy 1 bên thì ghép đúng trái–trái hoặc phải–phải; nếu chỉ thấy chéo (vai trái + hông phải) thì trả `None` để bề rộng cơ thể không biến thành góc nghiêng giả. |
| `extract_frame_sample(kpts, ...)` | Tạo `FramePoseSample`: (1) Đánh dấu `is_noisy_or_occluded` dựa trên `mean_conf_valid` (trên các khớp *nhìn thấy*, nên người bị khuất chân vẫn được giữ lại); (2) Tính **`torso_angle` trực tiếp trong không gian pixel không cắt biên** (`_matched_segment_pair(kpts_xy, ...)`, vẫn giữ `torso_dy = dy_px / h_px` và không đổi `normalize_frame`/`build_features` cho NN bit-exact parity) để tư thế nằm bẹp cực rộng (`w_px / h_px > 5.0`) không bị méo dựng đứng do kẹp `aspect <= 5.0`, cùng góc đùi, cẳng chân, chân tổng hợp, đường vai (`sh_span >= 0.15*scale`), đầu–vai (`head_sh`, đòi đủ cả 2 vai); (3) Tính **`is_plank_arm_propped`** (7 điều kiện đồng thời phát hiện chống tay thẳng đứng plank/hít đất/burpee, gồm cả chặn sàn tỷ lệ **`arm_dy >= 0.20 * scale_px`** để nạn nhân nằm gục đặt tay gần ngực không bị chặn nhầm). |
| `_smooth_scalar_series(values, valid_flags, timestamps, half_w, max_gap_seconds, endpoint_active_motion)` | **Bộ lọc trung vị 3 điểm không trễ (0-lag):** Điểm giữa dùng median lân cận trong khoảng `max_gap_seconds` (triệt 100% spike 1 frame, bảo toàn ramp đơn điệu); điểm cuối mới nhất giữ nguyên nếu cùng chiều và có đà (`|d1| >= 0.25*|d2|`) hoặc `endpoint_active_motion=True`, ngược lại kẹp về median để chặn nhiễu đột biến từ trạng thái đứng yên. |
| `compute_window_kinematics(samples, engineered_window, sustained_lag_steps=4, recent_tail_steps=5, max_gap_seconds=1.0)` | Tính `WindowKinematics`: (1) Tự điều chỉnh `lag` theo `dt` thực (ổn định kể cả `< 4 FPS`); (2) Quét `had_non_horizontal_prior` kiểm tra trước đó có tư thế không nằm ngang không (chặn trở mình trên giường); (3) Làm mượt 4 chuỗi góc/aspect và 11 khớp lõi (chặn teleport ở endpoint); (4) Tính vận tốc **chỉ trên các khớp đồng thời visible ở cả 2 thời điểm** chuẩn hóa về nhịp 15 Hz (`eff_lag = max(dt*15, 1)`), khử ngoại lai đầu (`hd_vel > 2.5*sh_vel`), chỉ tính tốc độ xoay thân chiều dương (`dangle > 0`, bỏ qua động tác đứng dậy), và tính tốc độ aspect nén chính xác bằng $\frac{\arctan(a_i) - \arctan(a_p)}{\text{eff\_lag}}$. |

---

### 2.3 `model.py` (1.021 dòng) — 3 Kiến trúc Deep Learning & Safe PyTorch Loader

**Vai trò:** Định nghĩa cả 3 kiến trúc mạng nơ-ron chuỗi thời gian (`ImprovedBiLSTM`, `STGCNFallNet`, `SkeletonTransformerFallNet`), bộ trích xuất đa luồng `SkeletonStreamExtractor`, tiện ích tính saliency khớp nhanh cho HUD và bộ nạp checkpoint PyTorch an toàn (`FallBiLSTMClassifier`).

#### Hằng số & Hàm tiện ích
- `EXPECTED_FEATURE_SCHEMA`: chuỗi xác thực 108 chiều.
- `_COCO_PARENT_IDX`: 17 chỉ số khớp cha giải phẫu COCO để tính vector xương (`bone_xy`).
- `_COCO_DIRECTED_EDGES`: 18 cạnh có hướng của khung xương người (4 thân, 6 đầu, 4 tay, 4 chân).

| Hàm | Nhiệm vụ & Chi tiết quan trọng |
| :--- | :--- |
| `_safe_checkpoint_globals()` | Trả về danh sách allowlist tối thiểu (`np.ndarray`, `np.dtype`, `_reconstruct`, `scalar`, 7 `np.dtypes.*`) để nạp `.pt` với **`weights_only=True`**, ngăn lỗ hổng RCE pickle mà vẫn đọc được `mean`/`std` NumPy của `fall_bilstm_v2.pt`. |
| `resolve_device(preferred="auto")` | Chọn thiết bị thực thi tối ưu theo thứ tự `cuda → mps → cpu` (hoặc dùng đúng thiết bị người dùng chỉ định). |
| `_build_coco17_adjacency()` | Xây ma trận kề chuẩn hóa 3 phân vùng `(3, 17, 17)` cho ST-GCN: $A_{\text{self}} = I_{17}$, $A_{\text{in}}$ (hướng tâm: cha→con) và $A_{\text{out}}$ (ly tâm: con→cha), chuẩn hóa theo bậc từng hàng. |
| `create_sequence_model(model_type, in_dim, hidden, dropout, cfg)` | Factory khởi tạo `ImprovedBiLSTM`, `STGCNFallNet` hoặc `SkeletonTransformerFallNet` từ chuỗi `model_type` trong metadata. |
| `extract_projection_feature_weights(model, in_dim=108)` | Tính chuẩn L2 theo cột của lớp chiếu đầu vào (`proj[0].weight` ở BiLSTM, trung bình `conv_k3`/`conv_k5` ở Transformer, vector 1 ở ST-GCN) để ước lượng trọng số từng đặc trưng mà không cần backprop. |
| `compute_fast_joint_importance(x_standardized, attn_weights, proj_feature_weights)` | Tính điểm quan trọng 17 khớp `(B, 17)` trong `[0, 1]` tốn `< 0.1 ms` cho `--explain-hud`: nhân `|x|` với trọng số Temporal Attention `α_t` và `proj_feature_weights`, cộng gộp các kênh `(x, y, conf, mask, vx, vy)` thuộc từng khớp rồi chia cực đại. |

#### Các Class & Kiến trúc mạng trong `model.py`
1. **`ImprovedBiLSTM(nn.Module)`:** `proj(108→96, LN+GELU+Drop)` → 2 tầng BiLSTM (`hidden=96`, out `192`) → `attn(192→64→1, Tanh+Softmax)` → **Dual Pooling** `cat([attn_pool, max_pool])` (`384`) → `head(384→96→1)`. Có `forward_with_attention(x) → (logits, attn)` và `forward(x) → logits`.
2. **`DropPath(nn.Module)`:** Stochastic Depth ngẫu nhiên bỏ qua nhánh residual lúc train; là no-op lúc eval/export ONNX.
3. **`SkeletonStreamExtractor(nn.Module)`:** Trích xuất on-the-fly từ `(B, T, 108)` ra `bone_xy (34)` = `xy - index_select(xy, parent_idx)` và gia tốc bậc 2 `acc (34)` = `vel[t] - vel[t-1]`, trả về 3 tensor: `nodes (B, 10, T, 17)`, `glob (B, T, 6)` và `flat (B, T, 176)`.
4. **`_AdaptiveSTGCNBlock(nn.Module)`:** Graph Conv không gian dùng $A_{\text{eff}} = A_{\text{fixed}} + A_{\text{adapt}}$ (`a_adapt` học được) → **Multi-Scale TCN 3 nhánh song song `k = 3, 5, 9`** → `tcn_fuse` → Residual + `DropPath` + `GELU`.
5. **`STGCNFallNet(nn.Module)`:** `SkeletonStreamExtractor` → `node_stem (10→96)` → 4 khối `_AdaptiveSTGCNBlock (96→96→120→144→192)` → Spatial Mean+Max Pool (`384`) nối với `glob_proj (6→48)` (`432`) → Temporal Attention + Max Pool (`864`) → `head (864→128→1)`.
6. **`_ExplicitMultiHeadSelfAttention(nn.Module)`:** Multi-Head Self-Attention viết tường minh bằng `qkv Linear → reshape → matmul(q, k^T)/sqrt(d_h) → softmax → matmul(attn, v) → out_proj` để đảm bảo 100% tương thích ONNX opset-17 & TensorRT FP16.
7. **`_PreNormTransformerBlock(nn.Module)`:** Khối Encoder Pre-Norm (LayerNorm trước MHSA và trước FFN `mlp_ratio=2.5`) kèm `DropPath`.
8. **`SkeletonTransformerFallNet(nn.Module)`:** `SkeletonStreamExtractor` → `flat (176)` → Dual-Scale Conv1d Stem (`k=3` ∥ `k=5`, `d_model=160`) + `pos_emb` → 4 khối `_PreNormTransformerBlock` → Temporal Attention + Max Pool (`320`) → `head (320→128→1)`.
9. **`CheckpointMetadata(frozen=True)`:** 15 trường metadata (`mean`, `std`, `threshold`, `seq_len`, `frame_stride`, `raw_dim`, `feature_dim`, `pose_model`, `feature_schema`, `cfg`, `test_metrics`, `temperature`, `model_type`, `is_ensemble`, `num_members`).
10. **`FallBiLSTMClassifier`:** Wrapper suy luận PyTorch hỗ trợ cả single model lẫn **Heterogeneous Ensemble** (mỗi thành viên có thể khác kiến trúc, khác `mean/std`, khác `temperature` và `weight`, kèm guard chặn trọng số `NaN`). Các phương thức:
    - `__init__`: nạp an toàn `weights_only=True`, kiểm tra chặt chẽ mọi metadata, **xác thực nghiêm ngặt `mean`/`std` từng thành viên ensemble** (đúng kích thước `(feature_dim,)`, hữu hạn, `std >= 0`, lùi sạch về `mean`/`std` cấp đỉnh khi `None` để không bao giờ đầu độc `scale_k`/`shift_k` bằng `NaN`), và tính trước hệ số biến đổi affine per-member `(_member_scales, _member_shifts)`.
    - `_prepare_batch_array(x_standardized)`: nhận 2D hoặc 3D, sanitize NaN/Inf.
    - `predict_with_explanation(x_standardized)` & `predict_standardized_batch(x_standardized)` (`@torch.inference_mode()`): chạy forward tất cả thành viên, tổng hợp có trọng số xác suất sau Temperature Scaling $\sum_k w_k \sigma(\text{logit}_k / T_k)$, trọng số attention $\sum_k w_k \alpha_k$, và `compute_fast_joint_importance()`.

---

### 2.4 `edge_runtime.py` (1.242 dòng) — ONNX, TensorRT & 2-Stage Adaptive Cascade + Auto-MPS

**Vai trò:** Cung cấp giao diện suy luận đồng nhất (`.meta`, `.backend_name`, `.predict_standardized_batch`, `.predict_with_explanation`) cho mọi backend biên (PyTorch, ONNX Runtime, TensorRT) và hiện thực hóa kiến trúc mặc định **All-in-One 2-Stage Adaptive Cascade + Auto-MPS**.

#### Các hàm tiện ích & Factory
| Hàm | Nhiệm vụ & Chi tiết |
| :--- | :--- |
| `_mps_available()` / `_is_v4_checkpoint(path)` | Kiểm tra Apple Silicon MPS sẵn sàng; xác nhận file là artifact v4 nằm trong thư mục `models/v4/`. |
| `metadata_sidecar_path(model_path)` | Trả đường dẫn `<stem>.meta.json` tương ứng với file `.onnx`/`.engine`. |
| `_resolve_named_io_outputs(output_names, output_shapes)` | Ánh xạ tường minh cặp đầu ra `("probs", "attn_weights")` theo tên chuẩn (kèm fallback theo rank 1D/2D) cho cả ONNX và TensorRT, đảm bảo không bao giờ tráo nhầm buffer xác suất và attention khi thứ tự binding thay đổi. |
| `_parse_edge_metadata(...)` | Phân tích và kiểm định chặt metadata (`feature_dim >= 1`, `raw_dim >= 1`, `seq_len >= 1`, `frame_stride >= 1`, `mean`/`std` hữu hạn & `std >= 0` trước khi kẹp `>= 1e-6`, `temperature > 0`, `threshold ∈ (0, 1)`, tự khôi phục `proj_feature_weights` đồng nhất nếu sai shape/không hữu hạn) để tạo `CheckpointMetadata` và `proj_feature_weights`. |
| `_load_sidecar_or_embedded_metadata(model_path, ort_session)` | Đọc metadata ưu tiên từ file `.meta.json` sidecar, nếu thiếu thì bóc từ thuộc tính `fall_meta_json` nhúng bên trong file `.onnx`. |
| `load_fall_classifier(checkpoint_path, device, backend, override_*)` | Factory thống nhất: tự suy backend từ đuôi file (`.onnx`, `.engine/.trt/.plan`, `.pt`); tự phân giải file sibling `.pt` khi yêu cầu `--backend pytorch` kèm đường dẫn `.onnx/.engine/.trt/.plan`, và tìm đủ bộ sibling `(".engine", ".trt", ".plan")` khi yêu cầu `--backend tensorrt`. |
| `load_all_in_one_classifier(device, backend, gate_threshold=0.20, mps_batch_threshold=3, ...)` | Factory cho profile mặc định `auto`: nạp Stage 1 (`fast`: ST-GCN v4) và Stage 2 (`accurate`: Hetero Ensemble 9 models) vào `AdaptiveCascadeFallClassifier`, tự tìm file `.pt` cho lazy Auto-MPS (tắt MPS nếu người dùng ép `--device cpu/cuda`). Nếu thiếu trọng số v4 thì lùi mượt về `fall_bilstm_v2.pt` (nhận diện đủ sibling `.engine/.trt/.plan` khi dùng TensorRT). |

#### 3 Class suy luận biên
1. **`OnnxFallClassifier`:**
   - Chọn Execution Provider (`CUDAExecutionProvider` khi có CUDA, tùy chọn `CoreMLExecutionProvider`, cuối cùng luôn có `CPUExecutionProvider`). Tối ưu `SessionOptions` (`ORT_ENABLE_ALL`, `inter_op=1`, `intra_op=min(4, cpu//2)` để tránh tranh chấp thread trên mạng chuỗi nhỏ).
   - Dùng `_resolve_named_io_outputs` để ghim đúng tensor `"probs"` / `"attn_weights"` và **kiểm định kích thước tĩnh `seq_len`/`feature_dim`** ngay lúc `__init__` lẫn `_prepare_batch` (báo lỗi rõ ràng nếu truyền `override_seq_len` lệch với file ONNX xuất tĩnh).
   - `predict_standardized_batch` chỉ yêu cầu đầu ra `[probs]` (nhanh hơn); `predict_with_explanation` lấy đủ `[probs, attn_weights]` rồi tính `compute_fast_joint_importance`.
2. **`TensorRTFallClassifier`:**
   - Giải mã `.engine`/`.trt`/`.plan` vào CUDA context và private `torch.cuda.Stream()`.
   - Hỗ trợ đồng thời **TensorRT 10.x (`execute_async_v3` + `set_tensor_address`)** và **TensorRT 8.x/9.x (`execute_async_v2` + ánh xạ `binding_is_input`/`get_binding_index`)**, định danh đầu ra qua `_resolve_named_io_outputs` và kiểm định kích thước tĩnh `seq_len`/`feature_dim`.
   - **An toàn lô & số học:** `_run_trt` tự động chia nhỏ batch lớn vượt `_profile_max_batch` qua `_run_trt_chunk`, và làm sạch `attn` trả về bằng `np.nan_to_num` trước khi tính saliency khớp.
   - **Điểm tinh tế đồng bộ CUDA:** Bắt buộc lấy `caller_stream = torch.cuda.current_stream()` **trước** khi vào `with torch.cuda.stream(self._stream):` rồi gọi `self._stream.wait_stream(caller_stream)` để đảm bảo dữ liệu copy lên GPU đã xong trước khi TensorRT chạy.
3. **`AdaptiveCascadeFallClassifier`:**
   - **Đồng bộ override & kẹp cổng an toàn (`__init__`):** Xác thực và áp dụng `override_threshold`, `override_seq_len`, `override_frame_stride` lên `self.meta` qua `dataclasses.replace`, đồng thời **kẹp `self.gate_threshold <= self.meta.threshold`** để mẫu dừng tại Stage 1 không bao giờ vượt qua `meta.threshold` mà bỏ qua thẩm định Stage 2 (ví dụ khi người dùng đặt `--threshold < 0.20`).
   - **Biến đổi Affine chính xác (`_to_fast_standardized`):** Đầu vào từ `anti_adl.py` được chuẩn hóa theo thống kê của Stage 2 (`accurate_clf`). Trước khi đưa vào Stage 1 (`fast_clf`), nhân với `re_scale = acc_std / fast_std` và cộng `re_shift = (acc_mean - fast_mean) / fast_std` (sai số ~`2.38e-7`; bỏ qua zero-copy nếu 2 bộ thống kê trùng nhau).
   - **Cơ chế leo thang (`predict_standardized_batch`, `predict_with_explanation`):**
     1. Chạy `fast_clf` (ST-GCN ~3.15 ms) trên toàn bộ batch `(N, T, F)`.
     2. Tìm chỉ số nghi ngờ `esc_idx = flatnonzero(p_fast >= gate_threshold)` (mặc định `0.20`, kẹp `<= meta.threshold`).
     3. Nếu `len(esc_idx) == 0` → trả ngay kết quả Stage 1 (tiết kiệm >90% chi phí).
     4. Ngược lại gọi `_run_stage2_probs` / `_run_stage2_with_explanation` **chỉ trên lát `x_acc[esc_idx]`** rồi ghi đè vào mảng kết quả Stage 1.
   - **Lazy Auto-MPS (`_get_mps_classifier`, `_to_mps_standardized`):** Khi `len(esc_idx) >= mps_batch_threshold (3)` trên máy Mac có MPS và tồn tại `fall_v4_hetero_ensemble.pt`, nạp lười 1 lần `FallBiLSTMClassifier(device="mps")` (chuyển `backend_name` sang `cascade-onnx+mps`, nhanh gấp `1.90×`); nếu có bất kỳ lỗi runtime nào thì tự ghi cờ `_mps_load_failed = True` và lùi êm về ONNX CPU.
   - **Telemetry (`reset_cascade_stats`, `cascade_stats`):** Thống kê chính xác `total_samples`, `stage1_only_samples`, `stage2_escalated_samples`, `escalation_rate`, `mps_batch_calls`, `mps_loaded`.

---

### 2.5 `anti_adl.py` (3.504 dòng) — Máy Trạng thái Đa người, Anti-ADL 3 Tầng & 4 Nhánh Phát hiện

**Vai trò:** Trái tim ra quyết định của toàn hệ thống. File này quản lý bộ đệm trượt theo từng người, lấy mẫu lại chuẩn 15.0 Hz, gọi suy luận AI theo batch, nối lại ID ByteTrack bị đứt và điều phối đồng thời **4 nhánh phát hiện té ngã**:
- **Nhánh 1 (`FALL`):** Mạng AI (v4 Cascade/Ensemble) + Bộ lọc Anti-ADL 3 tầng.
- **Nhánh 2 (`PIT_FALL`):** Rơi thẳng xuống hố ga/cống mở (Sub-Mode **2A** rơi tự do toàn thân, **2B** lún từ chân lên, **2C** `rim-clipped sink` neo đỉnh cục bộ).
- **Nhánh 3 (`OCCLUDED_FALL`):** Ngã nặng khuất sau vật cản tĩnh (**3A**) và lao xe tốc độ cao không phanh sau xe đỗ có khóa chống đi vòng (**3B**).
- **Nhánh 4A (`FALL`):** Tai nạn tốc độ cao ngã sụp trực diện ở mọi góc camera (xác nhận khi nằm thấy rõ `≥ 0.75s` hoặc mất dấu tại chỗ `≥ 1.00s`).

#### 6 Enum & Dataclass dữ liệu
1. **`PersonStatus(str, Enum)`:** 8 giá trị trạng thái (6 nhóm hiển thị HUD): `WARMUP="TRACKING"` (tương thích ngược), `NORMAL="NORMAL"`, `OCCLUDED="OCCLUDED"`, `ADL_SUPPRESSED="ADL FILTERED"`, `VERIFYING="VERIFYING"`, `FALL_CONFIRMED="FALL DETECTED"`, `PIT_FALL_CONFIRMED="PIT FALL DETECTED"`, `OCCLUDED_FALL_CONFIRMED="OCCLUDED FALL"`.
2. **`FallConfirmationEvent`:** Sự kiện phát ra đúng 1 lần tại thời điểm xác nhận ngã: `person_id` (ID chính tắc đơn điệu), `confidence`, `peak_confidence`, `timestamp_wall`, `kinematics`, `event_type` (`FALL | PIT_FALL | OCCLUDED_FALL`), `vanish_point_xy`, `onset_mono` (mốc thời gian trước rơi để chụp ảnh cứu hộ), `last_bbox_xyxy`, `reason`.
3. **`PlungePoint(frozen=True)`:** Mẫu quỹ đạo tốc độ gốc (*native FPS*) ghi từ **frame 1** (bỏ qua warmup AI): `t_mono`, `upper_y` (trung bình Y phần đầu+vai `{0..6}`), `hip_y`, `ankle_y`, `top_y`, `bot_y`, `cx`, `cy`, `h_px`, `valid_lower_count` (`{13..16}`), `valid_upper_count` (`{0..6}`), `torso_ok`, `torso_angle`, `aspect`, `bbox_xyxy`.
4. **`VanishedAlertMarker`:** Dấu hồng tâm đỏ lưu trên HUD trong `8.0s` (tối đa 64 dấu) tại vị trí nạn nhân `PIT_FALL` / `OCCLUDED_FALL` vừa biến mất.
5. **`PersonRenderInfo`:** Gói thông tin của 1 người để `visualizer.py` vẽ lên khung hình (`person_id`, `bbox_xyxy`, `keypoints`, `status`, `probability`, `detail_note`, `attn_weights`, `joint_importance`).
6. **`PersonTrackState`:** Toàn bộ trí nhớ của 1 người đang được bám vết: hàng đợi `samples (maxlen=30)`, `plunge_samples (maxlen=90)`, 3 chiều cao chuẩn (`ref_standing_h_px`, `ref_upper_h_px`, `initial_ref_h_px`), bộ đếm Anti-ADL (`consecutive_pos_windows`, `verifying_post_impact`, `post_impact_horizontal_hits`, `calm_upright_streak`, `calm_horizontal_streak`, `had_calm_sleeper_overlap`), và trạng thái Nhánh 4A (`last_high_speed_mono`, `peak_approach_speed_h_s/px_s`, `peak_approach_vec_xy`, `pre_crash_upper_y/bot_y/ref_h_px`, `calm_upright_streak_s`, `crash_collapse_onset_mono/hits/last_bbox/reason`).
   - Phương thức **`build_raw_window()`:** Ghép `samples` thành mảng `(30, 52)`; nếu mới có `3..29` bước thì **lặp lại frame đầu tiên về bên trái (left-pad)** để vận tốc khởi đầu bằng 0 mượt mà, không tạo bước nhảy giả.

#### Giải thích chi tiết TẤT CẢ 22 phương thức của `MultiPersonFallTracker`

##### A. Nhóm Đồng hồ, Quản lý ID & Chiều cao chuẩn
1. **`__init__(...)`:** Thiết lập cấu hình, lấy `seq_len`/`frame_stride`/`threshold` từ `classifier.meta`, `min_warmup = min(max(2, min_warmup_steps), seq_len)` (mặc định `3`), và khởi tạo các bộ nhớ giới hạn kích thước cho vận hành 24/7 (`tracks`, `_evicted_canonical_pids ≤ 4096`, `_calm_sleeper_zones`, `_recent_upright_appearances ≤ 8192`, `_recent_confirmed_falls ≤ 64`, `active_vanished_markers ≤ 64`, `_fast_dt_hist maxlen=120`).
2. **`_normalize_monotonic_clock(now_mono)`:**
   - **Lùi đồng hồ (`dt_raw < 0`):** Reset sạch toàn bộ track, bộ đệm và lịch sử `_fast_dt_hist` để tránh kẹt thời gian âm.
   - **Chống burst catch-up RTSP & tái khóa chuyển nhịp tăng FPS:** Học chu kỳ khung danh định `_nominal_frame_dt` từ trung vị 15 khung ổn định (`std/med < 0.15`); nếu bộ giải mã xả burst với `dt_raw < 0.75 * nom`, kẹp `dt_eff = nom` để tốc độ động tác chậm không bị nổ vận tốc giả. Nếu nhịp nhanh duy trì ổn định dài hạn (`_fast_dt_hist ≥ 120` khung liên tiếp & `_fast_dt_span_s ≥ 3.0s`, `std/med < 0.15`, ví dụ camera chuyển từ `15 → 30 FPS`), tự tái khóa `_nominal_frame_dt` sang nhịp mới thay vì kẹt tốc độ 2× vĩnh viễn.
3. **`_eff_to_raw_mono(eff_t, eff_mono, raw_mono)` *(static)*:** Ánh xạ mốc thời gian nội bộ `_eff_mono` về lại miền đồng hồ `now_mono` gốc của caller (`raw_mono - (eff_mono - eff_t)`) khi truy vấn `scene_guard.is_occluded_by_moving_vehicle` và xuất `FallConfirmationEvent.onset_mono` (Nhánh 2/3/4A), đảm bảo ảnh cứu hộ `PreEventFrameBuffer` và kiểm tra xe chạy ngang luôn đồng bộ kể cả sau RTSP burst.
4. **`_allocate_canonical_pid(raw_pid)`:** Cấp ID chính tắc đơn điệu tăng, không bao giờ tái sử dụng ID đang hoạt động hoặc ID vừa bị xóa trong vòng `300s` (`_evicted_canonical_pids`) — ngăn người mới bước vào bị dính nhầm cooldown 60s Telegram của người cũ.
5. **`_matches_displaced_calm_sleeper(person_id, bbox, sample, now_mono)`:** Chặn bẫy **hoán đổi ID người đang ngủ** — nếu 1 người nằm yên `≥ 8` bước bị đánh dấu `displaced=True` (do người đi ngang bị ByteTrack tráo ID hoặc làm rơi/gộp track người ngủ), hàm kiểm tra khoảng cách tâm `≤ 0.35` và khoảng cách trung vị 7 khớp neo `[0,5,6,11,12,15,16]` `≤ 0.35` trong `1.5s` để chặn báo giả `"Sleeper crossing swap"`.
6. **`_update_standing_reference(track, sample)`:** Cập nhật EMA cho:
   - `ref_standing_h_px` (khi đứng thẳng toàn thân: `leg_angle < 0.40`, `leg_dy_ratio ≥ 0.42`, đùi không nằm ngang, `aspect < 0.65`, `torso_angle < 0.25`, `torso_dy > 0.25`). Dùng `alpha = 0.45` khi đổi độ sâu `> 20%` (đi lại gần/xa camera), ngược lại `0.15`.
   - `ref_upper_h_px` (khi ngồi thẳng hoặc bị che chân: `torso_angle < 0.25`, `torso_dy > 0.32`, `aspect < 1.15`).

##### B. Nhóm Hình học & Máy trạng thái Anti-ADL 3 Tầng (Nhánh 1)
7. **`_is_horizontal_posture(sample, track)`:** Phân loại tư thế nằm sàn thật sự theo chuỗi luật chặt chẽ:
   - Loại ngay nếu `is_noisy_or_occluded` hoặc **`is_plank_arm_propped`** (chống đẩy/plank).
   - **Chấp nhận sớm — Ngã dọc trục 3D đồng phẳng (*Collinear 3D Axial Fall*):** Bắt ca ngã thẳng về phía/xa camera (`h/ref ≤ 0.60`, `aspect ≥ 0.90`, `torso_dy*h_ratio ≤ 0.18`, góc thân và chân gần trùng `|torso - leg| ≤ 0.30` & `|thigh - shin| ≤ 0.30` — điều không thể có khi quỳ/ngồi).
   - **Luật loại 0 (Chống ngồi/quỳ/cúi/gục bàn):** Loại nếu chân đứng (`leg_angle < 0.65`, `leg_dy ≥ 0.42`, `leg_dy_scale ≥ 0.38` trừ khi bị co mạnh `≤ 0.46H`), đùi dựng đứng (quỳ gối/lau sàn: `thigh_angle < 0.55`), hoặc cẳng chân dựng đứng (ngủ gục bàn/yoga gập người: `shin_angle < 0.55`).
   - **Luật 0b (Mất thân — webcam nửa trên):** Chấp nhận ngã ngang (`0.82 ≤ head_sh ≤ 2.35 & sh_line ≥ 0.85`) hoặc gục sâu (`head_sh ≥ 2.35, head_below_sh ≥ 0.30, aspect ≥ 1.90`); loại vai ngang bằng (`sh_line < 0.55`, chặn chống cằm/bước ra mép dưới).
   - **Luật 0c (Chống ngả sofa/ngồi xổm buộc dây giày):** Nếu `torso < 1.15` mà `torso_dy > 0.25`, loại trừ khi chân nằm bẹt sàn (`leg ≥ 1.43`) hoặc đầu gục hẳn (`head_sh ≥ 1.35`).
   - **3 Luật chấp nhận chính:** (1) Thân rộng nằm ngang `aspect ≥ 1.05` kèm `torso ≥ 0.82` (hoặc `≥ 0.40 & torso_dy ≤ 0.25` — chặn vươn tay chữ Y); (2) Nghiêng mạnh `torso ≥ 1.00` kèm `aspect ≥ 0.78` (hoặc ngã lộn ngược camera trần `torso ≥ 1.85, torso_dy ≤ -0.15`); (3) Co rút nằm sàn `h/ref ≤ 0.55, aspect ≥ 0.75`.
8. **`_is_upright_posture(sample, track)`:** Nhận diện tư thế đứng/ngồi thẳng (gồm 4 nhánh: đứng chuẩn `aspect < 0.80` — khi khuất thân `not torso_ok`, **loại thẳng chân nằm ngang `leg_angle ≥ 0.65` và vai nghiêng ngang `sh_line_angle ≥ 0.55`**, bắt buộc có bằng chứng thẳng đứng dương như `head_sh < 0.55`, `sh_line < 0.40` hoặc chân đứng `leg_angle < 0.55 & leg_dy_ratio ≥ 0.42`; đứng dang tay/ngồi thẳng `aspect < 1.50`; người già lưng còng `torso < 0.70` trên chân thẳng đứng; và webcam nửa trên `head_sh < 0.45`), có khóa bảo vệ không bao giờ gắn nhầm ca đang ngã dọc trục (`h/ref ≤ 0.70, torso_dy ≤ 0.30`) là đứng thẳng.
9. **`_has_rapid_fall_kinematics(kin, sample)`:** **Tầng 1 Anti-ADL** — Kiểm tra xung động học nhanh ở đuôi cửa sổ:
   - *Lối tắt ngã lăn từ trên giường xuống sàn:* `non_rigid_tumble` (góc đổi `≥ 0.08` hoặc aspect đổi `≥ 0.15`, chặn rung camera) + rơi xuống mạnh (`recent_downward ≥ 0.14`, hông rơi `≥ 0.11`).
   - *Yêu cầu chuẩn:* Phải từng ở tư thế không nằm ngang (`had_non_horizontal_prior`), hông phải thực sự di chuyển đi xuống (`hip_vel ≥ 0.015`, `hip_down ≥ 0.0085` — chặn xoay ghế/đứng dậy/gập bàn), vận tốc lõi `≥ 0.085` VÀ (`torso_angle_rate ≥ 0.085` HOẶC `damped_aspect_rate ≥ 0.070 & raw ≥ 0.100`).
10. **`_update_track_decision(track, prob, sample, kin, now_mono, now_wall)`:** Tiến bước **Máy trạng thái Anti-ADL 3 tầng**:
    - Duy trì `last_impulse_time` (trí nhớ `2.0s`), vùng `_calm_sleeper_zones` (chặn tráo ID người ngủ), và reset `post_impulse_horiz_streak = 0` ngay khi không còn thỏa đồng thời `is_horizontal and recent_rapid_impulse`.
    - **Nếu đã `fall_confirmed`:** Chờ ít nhất `4.0s` và `8` bước đứng thẳng liên tiếp (`recovery_upright_steps`) mới reset về `NORMAL ("Recovered")`.
    - **Tầng 3 (`verifying_post_impact`):** Đếm số bước nằm ngang sau va chạm; đạt **`≥ 3` bước nằm ngang** trong cửa sổ cơ sở `6` bước — **giữ mở rộng động `max_verif_steps` (tối đa `window + min_hits = 9` bước) miễn là `is_horizontal or post_impact_horizontal_hits > 0`** để vượt qua 1 nhịp rung khớp — → **XÁC NHẬN `FALL`**! Nếu đứng thẳng `≥ 2` bước liên tiếp (`post_impact_upright_streak >= 2`) hoặc hết hạn → hủy về `ADL_SUPPRESSED ("Upright post-motion")`.
    - **Tầng 1 & 2 (Giám sát thường):** Khi `prob >= threshold`: nếu có `recent_rapid_impulse` → tăng `consecutive_pos_windows`; đạt **`3` cửa sổ dương liên tiếp** thì chuyển sang `verifying_post_impact` (nếu đã nằm bệt liên tục `≥ 6` bước sau xung thì xác nhận ngay!). Nếu không có xung nhanh → chặn về `ADL_SUPPRESSED ("Slow transition")`. Khi `prob < threshold`: nếu đứng yên `≥ 2` bước thì xóa `last_impulse_time` để xung ngồi nhanh trước đó không rò sang lần nằm chậm sau này.

##### C. Nhóm Nối lại ID đứt & Phục hồi Ngã mờ chuyển động
11. **`_try_relink_switched_track(...)`:** Nối lại track cũ bị ByteTrack cắt ID:
    - Tính khoảng thời gian hợp lệ **`valid_dt` từ `last_valid_sample` (fallback `samples[-1]`)** thay vì `last_seen_time` vốn bị khung nhiễu đẩy lên, giúp tính đúng tốc độ xoay góc/khoảng cách khớp qua đoạn mờ chuyển động.
    - **3 Khóa chống người đứng cạnh (Bystander) cướp ID:** Cấm người đang đứng thẳng chiếm track đang `fall_confirmed`/`verifying`/có `crash_collapse_onset`, track vừa nằm ngang (`aspect ≥ 1.20`) trong `< 0.85s`, hoặc track đang ngã bị lệch kích thước/khoảng cách.
    - **Path A (`dt ≤ 1.0s` — Đổi ID ngắn hạn):** Có khóa **Unphysical Snap** dùng `valid_dt` (loại nếu góc thân nhảy `≥ 0.70 rad` với tốc độ `≥ 6.0 rad/s` trong `< 0.25s`, chặn người chăm sóc bước tránh làm lộ người nằm sẵn); so khớp theo `scale_ratio`, `containment`, khoảng cách tâm và trung vị 7 khớp neo.
    - **Path B (`max(dt, valid_dt) ≥ 0.20s` và `dt ≤ 3.50s` — Phục hồi ngã mờ chuyển động / che khuất ngắn):** Cho phép nối lại người xuất hiện ở tư thế nằm sụp (`h ≤ 0.65 * ref`, `aspect ≥ 0.85` hoặc ngã lộn ngược) với track trước đó đã có dấu hiệu ngã (`verifying`, `crash_collapse_onset`, tốc độ va chạm cao, `consec ≥ 1` nghiêng nặng, hoặc rơi tự do); nếu chưa xác nhận thì chốt `last_impulse_time` và mở cửa sổ xác minh nằm ngang mới.

##### D. Nhóm Nhánh 4A — Tai nạn Tốc độ cao Ngã Sụp trực diện (`FALL`)
12. **`_record_plunge_point` / `_record_confirmed_fall` / `_has_nearby_confirmed_fall`:** Ghi mẫu tốc độ gốc vào `plunge_samples` (tự khởi tạo `initial_ref_h_px`), và ghi/kiểm tra lịch sử fall gần đây trong bán kính `1.5 * ref_h` và `6.0s` để khử trùng lặp khi 1 nạn nhân bị tách thành 2 hộp.
13. **`_try_handoff_colocated_approach(...)`:** Khi ByteTrack đẻ ra 1 hộp trùng (`IoU ≥ 0.50`, `scale_ratio ≥ 0.75`, khớp trung vị `≤ 0.25`) ngay cạnh track đang lao tốc độ cao (`≥ 1.40 H/s`), chuyển giao **chỉ duy nhất ký ức vận tốc tiếp cận** sang hộp mới (không copy ID hay trạng thái xác nhận) để nếu hộp mới thay thế hộp cũ sau cú đâm thì Nhánh 4A vẫn đủ động năng.
14. **`_update_approach_kinematics(track, sample, bbox, eff_mono)`:** Chạy trên **mọi khung hợp lệ trước khi qua Rider guard**:
    - Làm mới neo chiều cao/đầu/chân (`pre_crash_ref_h_px`, `pre_crash_upper_y`, `pre_crash_bot_y`) cho người đi/lái thẳng ổn định (`_is_clean_approach_pt`: `aspect < 1.15`, `torso_angle < 0.60`, chống cúi tại chỗ), và cho phép **thích nghi chiều cao khi đi xa dần (`depth_moved_away` + đồng bộ cửa reset bình tĩnh `is_upright_tall`)** sau khi chiều cao lùi sâu `> 25%` phía sau cột/cây.
    - Tính tốc độ tức thời (`dt ∈ [0.065, 0.45]s`) và tốc độ di chuyển liên tục trên chuỗi tư thế thẳng (`0.18–0.65s`, `≥ 3` điểm, góc biến thiên `≤ 0.35 rad`, chặn sụp tại chỗ tự bịa tốc độ); ghi nhận `last_high_speed_mono` và vector vận tốc tiến `peak_approach_vec_xy` khi đạt `≥ 1.40 H/s`.
    - **Khóa xóa khi dừng bình tĩnh (`calm_upright_streak_s ≥ 0.45s` ở `< 0.65 H/s`):** Xóa sạch toàn bộ ký ức tốc độ cao để người vừa đỗ xe rồi cúi kiểm tra lốp không bao giờ báo giả.
15. **`_evaluate_crash_collapse(track, sample, bbox, eff_mono, now_wall, raw_mono)`:** 6 cổng vật lý đồng thời của Nhánh 4A:
    - Cổng 1: Hủy ngay nếu đứng thẳng dậy (`h ≥ 0.72H & torso < 0.60`).
    - Cổng 2: Còn ký ức tốc độ cao `≥ 1.40 H/s` trong `3.5s` và không chống tay plank.
    - Cổng 3: **Khựng/bật lùi theo phương tiến** ($v_{\text{fwd}} = \vec{v}_{\text{curr}} \cdot \hat{u}_{\text{approach}} \le 0.45 \cdot v_{\text{peak}}$).
    - Cổng 4: **Tư thế sụp đổ dưới đất** (`h/ref ≤ 0.58`, `aspect ≥ 1.35`, `torso ≥ 0.90 rad`) + loại mọi chân/đùi/cẳng chân đứng thẳng (chặn người cúi cứu nạn nhân).
    - Cổng 5: **Đầu rơi thực sự** (`head_drop ≥ 0.25H` + `leg ≥ 0.90` khi thấy chân; hoặc `head_drop ≥ 0.35H` + `bot_y` sát mặt đường + `torso ≥ 1.05` khi chân bị bánh xe che).
    - Cổng 6: Nằm gục bền vững **`≥ 0.75s`** (`≥ 2` nhịp) với tốc độ sàn thấp (`≤ 0.65 H/s`) và không trùng fall gần đó → phát `FallConfirmationEvent("FALL")` với `onset_mono` đã ánh xạ qua `_eff_to_raw_mono`.

##### E. Nhóm Nhánh 2 (`PIT_FALL`) & Nhánh 3 (`OCCLUDED_FALL`) & 4A Mất dấu
16. **`_is_border_walkout(...)`:** Chặn báo giả khi người đi ra khỏi 4 mép khung hình (`margin = 4%`), nhưng ở mép dưới vẫn cho phép bắt cú rơi bạo lực (`peak_vy ≥ 1.35 H/s`) khởi phát sâu bên trong khung.
17. **`_has_far_side_reemergence(...)`:** Khóa **Anti-Pass-Behind** cho Nhánh 3B: kiểm tra cả người đang hiện diện lẫn `_recent_upright_appearances` sau `last_seen + 0.10s` xem có ai thẳng đứng xuất hiện quanh hoặc phía bên kia xe tĩnh theo hướng di chuyển không → nếu có thì chứng tỏ người chỉ đi vòng qua sau xe, hủy báo động vĩnh viễn.
18. **`_smooth_plunge_series(values, timestamps)`:** Bộ lọc trung vị 3 điểm không trễ cho chuỗi `upper_y`, `top_y`, `bot_y`, `h_px` của Nhánh 2 (kiểm xu hướng `0.35s` ở 2 đầu mút để triệt spike 1 frame từ YOLO mà giữ nguyên độ dốc rơi thật).
19. **`_evaluate_vanished_tracks(...)`:** Kiểm tra từng track vắng mặt (dùng `_eff_to_raw_mono` cho truy vấn xe đang chạy & `onset_mono`):
    - Chạy **5 khóa chung chống báo giả:** (1) `_is_border_walkout`, (2) vùng `safe_exit` (hầm đi bộ/cầu thang), (3) bị **xe đang chạy** che (`is_occluded_by_moving_vehicle`), (4) **lên cửa cabin xe đỗ** (`is_boarding_parked_vehicle`), (5) **`reappeared_upright_nearby` dùng chung** kiểm tra cả `active_upright_centers` lẫn lịch sử `_recent_upright_appearances` (`t_app ≥ last_seen_time + 0.10`, `pid_app != track.person_id`, khoảng cách `≤ 0.55 * max(ref_h, uscale)`).
    - **Nhánh 2 (`PIT_FALL`):** Tìm đỉnh trước sụt `pit_apex_idx` trên `sm_upper_y` (cách cuối `≥ 0.08s`, **phá hòa vùng bằng phẳng `≤ 0.01 * max(sm_h)` về chỉ số muộn nhất** ngay trước cú rơi cho người đi ngang vào miệng hố) và chuẩn hóa theo chiều cao cục bộ tại hố `local_pit_ref_h`. Yêu cầu rơi thẳng đứng chiếm ưu thế, tốc độ rơi `≥ 1.35 H/s` (`1.1475` trong vùng `hazard`), biến mất `≥ 1.20s` (`0.80s` trong `hazard`), và thỏa 1 trong 3 chế độ con:
      - **2A (`whole_body_drop`):** Đầu (`≥ 0.42H`), hông (`≥ 0.30H`), cổ chân (`≥ 0.18H`) cùng tụt.
      - **2B (`bottom_up_sink`):** Đầu cửa sổ (kiểm tra đối chiếu cả `first_p` lẫn **`apex_p` + `local_pit_ref_h`** cho kịch bản đi xa rồi lún chân) còn `≥ 2` khớp chân, cuối cửa sổ mất sạch khớp chân (`0`), đầu tụt xuống ngang mức hông cũ.
      - **2C (`rim_clipped_sink`):** Bắt sụt cống/hố ga ngay cả khi YOLO kẹt chân ảo ở miệng hố — rơi đứng mạnh (`≥ 1.40×` ngang), đầu/đỉnh hộp hạ sâu (`≥ 0.25H / 0.26H`), tốc độ trung bình `≥ 0.55 H/s`, **hộp co chiều cao `≥ 22%`** trong khi **đáy hộp ghim tại mép cống (`bot_drift ≤ 0.16H`)**, dáng hẹp thẳng (`aspect < 0.90`) và không xuất hiện lại quanh miệng hố.
    - **Nhánh 3A (`OCCLUDED_FALL` tĩnh):** Đang ngã nặng (`verifying` hoặc `prob >= thr` + xung `≤ 2s`, nằm ngang hoặc `torso ≥ 0.92`, hông tụt `≥ 0.25H`) rồi biến mất dưới vật cản tĩnh (`1.40s` nếu `find_static_occluder` thấy bàn/xe đỗ; `3.65s` nếu không thấy vật cản để nhường đường cho Relink).
    - **Nhánh 3B (`OCCLUDED_FALL` va chạm tốc độ cao):** Đâm về phía **xe tĩnh (`vehicle`)** ở `≥ 1.40 H/s`, không phanh (`tail ≥ 55%`), bị che dần, vượt qua khóa `_has_far_side_reemergence`, và biến mất lâu hơn `max(1.40s, min(3.5s, 1.4 × thời_gian_đi_hết_xe))`.
    - **Nhánh 4A mất dấu tại chỗ:** Đã khởi phát `crash_collapse_onset_mono`, không thấy ai khác đứng dậy trong bán kính `0.85H` (lọc tường minh **`pid_app != track.person_id`**), đã trôi `≥ 1.00s` từ lúc sụp và biến mất `≥ 0.75s` → xác nhận `FALL`.

##### F. Hàm Điều phối tổng mỗi khung hình
20. **`process_detections(track_ids, bboxes_xyxy, keypoints_batch, now_mono, now_wall, frame_shape, scene_guard, roi_manager)`:**
    1. Chuẩn hóa đồng hồ `_normalize_monotonic_clock`.
    2. Khử trùng raw ID trong cùng frame (giữ mẫu có `(valid_count, mean_conf_valid)` cao nhất).
    3. Quét trước hoán đổi ID người đang ngủ (`displaced=True` cả khi người ngủ bật dậy đột ngột lẫn **khi track người ngủ bị rơi/gộp mất khỏi `active_canonical_pids`**, bảo toàn `ztime` gốc).
    4. Duyệt từng người: Relink / cấp ID chính tắc → bỏ qua nếu `is_noisy_or_occluded` → chuyển giao hộp trùng `_try_handoff_colocated_approach` → ghi `_record_plunge_point` → ghi nhật ký người đứng `_recent_upright_appearances` (**loại trừ tư thế đã sụp đổ `aspect ≥ 1.50` hoặc `h_px ≤ 0.65 * ref_h`**) → phục hồi ngã cùng ID bị gián đoạn mờ `0.45–2.0s` → **bộ lấy mẫu phân số 15.0 Hz** (`sample_dt_accum` hướng về `target_dt = frame_stride / 30.0`) đẩy vào `track.samples` + cập nhật chiều cao chuẩn → cập nhật `_update_approach_kinematics` → **kiểm tra Non-destructive Rider guard** (nếu đang lái xe thẳng thì hiển thị `"Rider"` và bỏ qua chấm AI, vẫn giữ nguyên lịch sử!) → đưa vào `pending_eval` nếu đủ `min_warmup (3)` và đúng nhịp 15 Hz.
    5. **Suy luận AI 1 batch duy nhất** (`build_features` → `standardize_features` → `classifier.predict_*`) rồi chạy `_update_track_decision` cho từng người trong batch.
    6. Chạy `_evaluate_crash_collapse` (Nhánh 4A) cho các ứng viên hiển thị.
    7. Chạy `_evaluate_vanished_tracks` (Nhánh 2, 3A, 3B, 4A mất dấu).
    8. Dọn rác các track quá hạn `max_lost_seconds (4.0s)`, dấu hồng tâm quá `8.0s`, tombstones quá `300s`, vùng ngủ quá `2.0s`, nhật ký đứng quá `4.5s` và fall gần đây quá `10.0s`.

---

### 2.6 `outdoor_guard.py` (1.331 dòng) — HeavySceneGuard, ROI, Clutter Filter & Ảnh Cứu hộ

**Vai trò:** Cung cấp ngữ cảnh môi trường (tách **xe đang chạy** vs **xe đỗ/bàn ghế tĩnh**, phát hiện hố ga/cống mở, quản lý vùng ROI cố định, lọc nhiễu ngoại cảnh, khóa người đi xe máy Hà Nội, và ghép ảnh cứu hộ BEFORE/NOW).

#### Hằng số & 9 Hàm tiện ích cấp module
- **5 nhóm Open-Vocabulary Prompt (22 nhãn):** `OUTDOOR_VEHICLE_PROMPTS` (`car, bus, truck, van`), `OUTDOOR_TWO_WHEELER_PROMPTS` (`motorcycle, scooter, motorbike, bicycle`), `OUTDOOR_FURNITURE_PROMPTS` (`table, desk, sofa, couch, chair, bench, counter`), `OUTDOOR_ANIMAL_PROMPTS` (`dog, cat`), `OUTDOOR_HAZARD_PROMPTS` (`open manhole, sewer hole, road pit, construction hole, drain`).
- `_COCO_CLASS_MAP`: ánh xạ 11 lớp COCO-80 (`1,2,3,5,7,13,15,16,56,57,60`) cho model closed-set (`yolo11*-seg`, `rtdetr`).
- `_OUTDOOR_TRIGGER_CATEGORIES = {"vehicle", "two_wheeler", "motorcycle", "hazard"}`.

| Hàm | Nhiệm vụ & Chi tiết |
| :--- | :--- |
| `classify_prompt_category(label)` | Quy nhãn chuỗi về 1 trong 6 nhóm (`vehicle`, `two_wheeler`, `static_furniture`, `animal`, `hazard`, `other`). |
| `find_local_env_weights(...)` | Dò thuần trên đĩa (không bao giờ tải mạng) trả đường dẫn trọng số phân vùng đầu tiên có sẵn theo chuỗi `yoloe-11l-seg → yolo11l-seg → yolo11s-seg → yolo11n-seg`. |
| `has_local_env_weights(...)` | Kiểm tra nhanh trọng số chính/phụ có sẵn cục bộ không. |
| `has_outdoor_traffic_or_hazard(obstacles)` | Trả `True` nếu khung hình có xe cộ hoặc hố nguy hiểm (cố tình bỏ qua bàn ghế/thú cưng) để kích hoạt chuyển trạng thái `[auto:indoor] → [auto:outdoor]`. |
| `compute_fps_normalized_stride(base_stride, effective_fps, target_hz)` | Tính stride quét môi trường `max(base_stride, round(effective_fps / target_hz))` để giữ nhịp quét ổn định (`~1.5 Hz` thăm dò, `~5.0 Hz` ngoài trời) dù video chạy 30 hay 60 FPS. |
| `_sanitize_bbox_xyxy` / `_sanitize_polygon` / `_bbox_iou` | Làm sạch tọa độ hữu hạn, sắp lại `x1<=x2, y1<=y2`, kiểm đa giác `≥ 3` đỉnh, tính IoU. |
| `filter_outdoor_clutter_detections(...)` | Lọc rác đầu vào YOLO-Pose trước tracker: loại bbox `< 24px`, hộp nằm trong `ignore_zones`, chó mèo bị nhận nhầm người (`IoU ≥ 0.45` với `animal` và `mean_conf < 0.65`), và bóng ma khung xương (mọi khớp chụm lại `< 4px`). |

#### 4 Class chính trong `outdoor_guard.py`
1. **`TrackedObstacle` (dataclass):** Lưu `obs_id`, `category`, `label`, `bbox_xyxy`, `mask_polygon`, vận tốc `vx/vy/speed_px_s`, `is_moving`, `moving_streak`, `seen_count`, và bộ đệm lịch sử tâm `_center_history (deque maxlen=4)` phục vụ kiểm tra dịch chuyển ròng chống rung mask xe đỗ.
   - `center`, `scale_px`.
   - `contains_point(px, py, pad_px)`: dùng `cv2.pointPolygonTest(..., measureDist=True) >= -pad_px` chính xác từng pixel khi có mask polygon (fallback bbox).
   - `overlap_fraction_with_bbox(target_bbox, grid_n=5)`: **Lưới 5×5 (25 điểm)** bên trong hộp mục tiêu thử với mask polygon! Giải quyết lỗi hộp chữ nhật AABB của xe đỗ chéo bị phình to nuốt nhầm người đi bộ cạnh xe.
2. **`ROIPolygon` & `ROIZoneManager`:** Đọc JSON vùng tọa độ chuẩn hóa `[0..1]` (`from_json_file`, `from_dict`) cho 3 nhóm vùng: `hazard_zones` (`match_hazard_zone`), `safe_exit_zones` (`match_safe_exit`), và `ignore_zones` (`is_in_ignore_zone`), kiểm tra điểm nằm trong đa giác qua `_point_in_zones`.
3. **`HeavySceneGuard` (16 phương thức):**
   - `__init__`, `set_detect_stride` (tự thu hẹp `_observed_detect_dt` khi stride giảm), **`_effective_obstacle_memory()`** (giữ đúng `obstacle_memory_seconds` khi gọi `update_obstacles()` trực tiếp, và tự mở rộng an toàn tới `min(4.0, cadence_dt * 1.35 + 0.25)` khi `update_from_frame()` đo được chu kỳ quét FPS thấp như 10 FPS với `stride=15`), `has_outdoor_traffic_or_hazard`, `compute_fps_normalized_stride`.
   - `_init_single_model` & `_load_scene_model`: hỗ trợ 4 họ mô hình theo tên file — `YOLOE` (open-vocab + text prompt embeddings + pixel masks), `RT-DETR`, `YOLO-World`, và `YOLO*-Seg` (COCO-80 masks); nếu lỗi cả chính & phụ thì hạ cấp êm về `_model = None`.
   - `update_from_frame` & `_unpack_ultralytics_result`: chạy suy luận theo `detect_stride`, đo nhịp `_est_frame_dt` / `_observed_detect_dt` (reset sạch khi đồng hồ lùi `df < 0`), và bóc bbox + mask polygon.
   - `update_obstacles` & `_prune_expired`: ghép vật cản cùng loại bằng **ghép cặp 1-1 tối ưu toàn cục** (`candidate_pairs` ưu tiên IoU + khóa tỷ lệ kích thước `scale_ratio >= 0.45`), dự đoán tâm theo vận tốc **`(tcx + vx*dt, tcy + vy*dt)`** cho `vehicle`/`two_wheeler` kèm cửa thu giữ thích nghi `dt` (`min(1.15, max(0.55, 0.45 + 2.5*dt))` khi `dt <= 0.45s`), tính vận tốc EMA (`0.6/0.4`) và phân loại **MOVING vs STATIC**: bắt buộc chặt **`is_moving = (moving_streak >= 2)`** (đã bỏ nhánh tắt 1 khung `norm_speed >= 0.45`) kèm kiểm tra dịch chuyển ròng trên `_center_history` (`norm_speed >= 0.22`, `inst_norm_speed >= 0.15`, `net_norm_speed >= 0.18` và giảm chấn EMA `0.25×` khi `net_norm_speed < 0.15`) để triệt tiêu hoàn toàn gai `is_moving` giả do gộp mask/nảy lại quanh xe đang đỗ! Lưu lịch sử xe đang chạy vào `_moving_vehicle_history (maxlen=60, 3s)`. Xóa vật cản hết hạn theo `hazard_memory_seconds (15s)` cho `hazard` và `_effective_obstacle_memory()` cho các loại còn lại.
   - **5 phương thức truy vấn ngữ cảnh gọi từ `anti_adl.py`:**
     1. `is_occluded_by_moving_vehicle(person_bbox, vanish_mono, now_mono)`: `True` chỉ khi **xe đang chạy** phủ `≥ 22%` hộp người trong `[vanish - 0.65, now + 0.1]` (xe đỗ/bàn không bao giờ kích hoạt).
     2. `is_boarding_parked_vehicle(...)`: `True` chỉ khi người đi chậm (`< 1.35 H/s`), di chuyển ngang (`dx ≥ 0.8*dy`, `dy < 0.35`) vào **60% nửa trên cabin** của xe đỗ (không bao giờ chặn cú rơi xuống gầm 40% dưới hay cú đâm tốc độ cao!).
     3. `find_static_occluder(person_bbox, velocity_xy, categories)`: tìm vật cản **đứng yên** đang chồng lấn (`≥ 12%`), kề sát, hoặc nằm trên quỹ đạo chiếu thẳng phía trước `0.12s / 0.25s` (phục vụ Nhánh 3A & 3B).
     4. `is_active_two_wheeler_rider(person_bbox, torso_angle_rad, is_horizontal, height_ratio)`: **Khóa người đi xe máy không phá hủy** — trả `False` ngay lập tức nếu nằm ngang, `torso ≥ 0.72 rad` (~41°), `height_ratio ≤ 0.72`, hoặc xe đã dừng (`not is_moving`); chỉ trả `True` khi đang ngồi thẳng lái xe 2 bánh đang chạy (`overlap ≥ 18%` hoặc `IoU ≥ 15%`).
     5. `is_in_dynamic_hazard(pt_xy)`: trả nhãn hố/cống nguy hiểm chỉ khi đã được YOLOE thấy tối thiểu **`seen_count >= 2`** lần (chống ảo giác 1 frame).
4. **`PreEventFrameBuffer` (6 phương thức):**
   - `record(frame, now_mono)`: lưu vòng đệm ở `5 Hz` tối đa `3.5s` (tự xóa đệm nếu đồng hồ lùi).
   - `get_frame_near(target_mono)`: lấy bản sao khung hình gần mốc thời gian rơi `onset_mono` nhất.
   - `_ensure_bgr_uint8`, `_fit_header_text`: chuẩn hóa ảnh BGR 3 kênh và cắt tiêu đề bằng tìm kiếm nhị phân.
   - `compose_rescue_snapshot(...)`: ghép ngang ảnh đôi **Trái (BEFORE/ONSET — khung cam quanh nạn nhân + mũi tên đỏ chỉ hướng rơi đặt ngoài hộp)** | vạch trắng | **Phải (NOW — hồng tâm đỏ + chữ thập trắng chỉ đúng điểm biến mất)** kèm thanh tiêu đề phía trên để gửi Telegram cứu hộ.

---

### 2.7 `main.py` (1.333 dòng) — Nhạc trưởng `FallDetectionEngine` & CLI

**Vai trò:** Điểm vào chương trình dòng lệnh (`python3 main.py ...`) và lớp `FallDetectionEngine` kết nối tất cả các module lại thành vòng lặp thời gian thực hoàn chỉnh.

#### 4 Hàm hỗ trợ cấp module
- `_resolve_yolo_weights(weights_spec, fallback_model)`: phân giải file YOLO ở CWD / `PROJECT_DIR`, giữ nguyên tên bare hub (như `yolo11m-pose.pt`) để Ultralytics tải khi cần, còn đường dẫn lồng sai thì cảnh báo và lùi về fallback.
- `_resolve_tracker_config(tracker_spec)`: phân giải file YAML tracker (`bytetrack_fall.yaml`).
- `describe_classifier(classifier, model_profile)`: tạo chuỗi log khởi động 1 dòng mô tả rõ profile, cổng Cascade Stage 1→Stage 2, số member, ngưỡng và backend.
- `setup_logging(level)`: định dạng log thống nhất.

#### Lớp `FallDetectionEngine` (12 phương thức)
1. **`__init__(config)`:** Khởi tạo theo 5 bước: (1) Resolve device & nạp classifier (`load_all_in_one_classifier` nếu profile `auto` không ghi đè `--checkpoint` và backend `auto|onnx`, ngược lại `load_fall_classifier`); (2) Ghi nhận cờ override YOLO/imgsz/det_conf và nạp `YOLO11-Pose`; (3) Khởi tạo `MultiPersonFallTracker`, `PreEventFrameBuffer`, `ROIZoneManager`, và `HeavySceneGuard` (ở `scene_mode="auto"`, chỉ khởi tạo khi có file seg cục bộ hoặc ROI, **không tải mạng**); (4) Khởi tạo `TelegramAlertService`; (5) Chạy `_pre_warmup_models()`.
2. **`effective_scene_label` (property):** Trả `"auto:indoor"`, `"auto:outdoor"`, `"indoor"` hoặc `"outdoor"`.
3. **`_is_manual_checkpoint_override(config)` & `_effective_model_profile(config, classifier)`:** Phát hiện xem người dùng có truyền `--checkpoint` thủ công hay hệ thống đang chạy fallback về `legacy-v2` không.
4. **`_update_auto_scene_state(scene_obstacles, stream_clock)`:** Máy trạng thái nâng `[auto:indoor] → [auto:outdoor]` (siết stride sang `~5 Hz`) ngay khi thấy phương tiện/hố nguy hiểm, và hạ ngược lại sau `10.0s` yên tĩnh (nới stride về `~1.5 Hz`).
5. **`_find_local_file` / `_instantiate_yolo_pose` / `_warmup_pose_model`:** Tìm file cục bộ thuần; truyền `task="pose"` cho YOLO `.onnx/.engine`; warm-up bằng `.predict()` (không dùng `.track()` để không làm bẩn trạng thái ByteTrack).
6. **`_maybe_upgrade_auto_hd_pose(frame_w, frame_h)`:** Trong `scene_mode="auto"`, khi thấy camera `>= 1920px` và người dùng chưa ép `--yolo-weights`/`--imgsz`, tự nâng lên file cục bộ `yolo11m-pose.pt @ 960px, det_conf=0.22` kèm cơ chế **try/except rollback** khôi phục nguyên trạng model cũ nếu nạp/warm-up lỗi.
7. **`_pre_warmup_models()`:** Warm-up cả YOLO và classifier, luôn gọi `classifier.reset_cascade_stats()` trong `finally` để không làm lệch thống kê Cascade.
8. **`_extract_tracked_poses(frame)`:** Chạy `pose_model.track(persist=True)`, lọc an toàn tensor None/sai shape/non-finite và làm tròn ID bằng `np.rint`.
9. **`run(max_frames=None)`:** Vòng lặp chính đã mô tả ở Phần 1.2, tích hợp:
   - Hạ nhịp thông minh file cục bộ HD+ (`width >= 1280, fps >= 50` → `frame_step = round(fps/30)` dùng `stream.skip_frames()`, `effective_fps = fps / frame_step`).
   - Chuẩn hóa stride `HeavySceneGuard` theo `effective_fps`.
   - Tính `stream_clock` chống burst catch-up cho live stream (`min_live_dt = 0.8/fps`, trần `+0.75s`) và chính xác `raw_frame_idx / fps` cho file video.
   - Tối ưu headless không vẽ overlay khi không cần; khởi tạo lười `VideoWriter` theo `effective_fps`; chỉ thu nhỏ ảnh preview `cv2.imshow` tối đa `1280px` (`cv2.INTER_AREA`); tự chuyển headless nếu gặp `cv2.error` trên môi trường không có GUI.
   - Dọn tài nguyên an toàn trong `finally`, log thống kê Cascade (`escalation_rate%`, `mps_batch_calls`) và trả dict tổng kết phiên chạy.

#### `parse_args(argv)` & `main(argv)`
- `parse_args`: phân tích và kiểm tra chặt chẽ toàn bộ **22 cờ CLI** (`--source`, `--checkpoint`, `--model-profile`, `--yolo-weights`, `--imgsz [64..4096]`, `--det-conf (0..1)`, `--tracker`, `--warmup-steps >=2`, `--device`, `--backend`, `--explain-hud`, `--scene`, `--env-model`, `--no-env-model`, `--roi-config`, `--disable-pit-fall`, `--threshold (0..1)`, `--telegram-token`, `--telegram-chat-id`, `--no-telegram`, `--no-display`, `--no-fps-cap`, `--save-output`). Khi chọn `--scene outdoor`, tự nâng `yolo11m-pose.pt @ 960, det_conf=0.22` nếu không có cờ ghi đè.
- `main`: bọc chạy engine, trả mã thoát `0` (thành công), `130` (`Ctrl+C`), `1` (lỗi cấu hình/nguồn video).

---

### 2.8 `stream_loader.py` (550 dòng) — Đọc Webcam / RTSP / MP4, Reconnect & Redaction

**Vai trò:** Đọc đồng nhất 3 loại nguồn video (File cục bộ, Webcam USB, Luồng mạng RTSP/RTSPS/RTMP/RTMPS/HTTP/HTTPS) với độ trễ thấp, tự kết nối lại và che tuyệt đối mật khẩu/token trong mọi log.

#### Các hàm bảo mật & tiện ích
- `_is_sensitive_query_key(raw_key)` & `_redact_query_secrets(query)`: giải mã phần trăm và che giá trị của 13 khóa nhạy cảm (`password`, `token`, `secret`, `sig`, `apikey`…) cùng 9 chuỗi con (`signature`, `credential`, `access_key`…) mà không mã hóa lại các tham số khác.
- `redact_url_credentials(source)`: che cả `user:pass@` (xử lý được cả mật khẩu chứa ký tự đặc biệt `/ ? # @` chưa encode nhờ regex `_HOST_PORT_RE` và `_AFTER_AT_HOST_RE`) lẫn query string nhạy cảm.
- `_is_valid_frame(frame)` & `_safe_positive_int(raw_val, default)`: kiểm tra khung hình ndarray hợp lệ và chuyển đổi kích thước OpenCV an toàn trước NaN/Inf.
- `normalize_video_source(source)`: phân loại nguồn (chặn `bool` vì `isinstance(True, int)`, chỉ nhận chữ số ASCII cho webcam, nhận diện 6 giao thức mạng) → `(parsed_source, is_live)`.

#### Lớp `VideoStreamReader` (8 phương thức)
- `__init__`: thiết lập `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|stimeout;5000000"` cho luồng mạng, mở capture, đọc FPS/W/H an toàn, và chỉ khởi chạy daemon thread `"RTSPFrameGrabber"` cho luồng mạng.
- `_open_capture()`: mở `cv2.VideoCapture` và đặt `CAP_PROP_BUFFERSIZE = 1` cho nguồn live.
- `_rtsp_reader_loop()`: vòng chạy nền liên tục lấy khung mới nhất (`_latest_frame`, `_latest_seq`) rồi gọi `_cond.notify_all()`; khi đứt mạng thì đóng capture cũ, chờ có thể ngắt `_stopped.wait(reconnect_delay)` và mở lại tối đa `max_reconnect_attempts` lần.
- `grab()` & `skip_frames(count)`: nhảy khung file cục bộ bằng `cap.grab()` không giải mã BGR (tăng tốc ~3× cho file 60 FPS; là no-op trên nguồn live/RTSP).
- `read()`: chia 3 nhánh — (1) File cục bộ chịu được tới 31 khung lỗi liên tiếp; (2) Webcam thử lại trên handle cũ `< 3` lỗi rồi mới mở lại thiết bị; (3) RTSP chờ trên `Condition` và trả bản sao `.copy()` của khung mới nhất tránh xung đột bộ nhớ.
- `release()` & `__enter__/__exit__`: **Thiết kế chống segfault C++:** join thread RTSP tối đa `2.0s`; chỉ gọi `cap.release()` ở luồng chính nếu thread nền đã dừng hẳn (nếu thread còn kẹt trong C++ `cap.read()` thì để block `finally` của chính thread nền giải phóng).

---

### 2.9 `telegram_alert.py` (686 dòng) — Cảnh báo Telegram Bất đồng bộ, Retry & Cooldown 60s

**Vai trò:** Gửi ảnh cảnh báo qua Telegram Bot API (`sendPhoto`) trên luồng nền không chặn vòng lặp video, đảm bảo không spam (cooldown 60s/người), chống mất cảnh báo khi lỗi mạng/429, và che token tuyệt đối.

#### Bảo mật & Hàm hỗ trợ
- **`_BotTokenRedactingFilter(logging.Filter)` & `_install_urllib3_token_filter()`:** Gắn tự động lên 3 logger `urllib3.*` để thay `/bot<TOKEN>/` → `/bot***/` ngay cả khi bật chế độ log DEBUG.
- `_finite_float`, `_clean_credential`, `_is_telegram_ok_response(resp)` (kiểm HTTP 200 và JSON `{"ok": true}`), `_extract_retry_after(resp)` (đọc độ trễ HTTP 429 từ JSON `parameters.retry_after` hoặc header `Retry-After`, kẹp tối đa `5.0s`).
- **`AlertPayload(frozen=True)`:** Bản tin bất biến gồm 12 trường (`person_id`, `confidence`, `timestamp_str`, `source_label`, `jpeg_bytes`, `torso_angle_deg`, `aspect_ratio`, `saved_path`, `reserved_mono`, `prev_mono`, `event_type`, `extra_note`).

#### Lớp `TelegramAlertService` (15 phương thức)
- `__init__`, `is_configured`, `status_summary`, `cooldown_remaining`.
- `_prune_expired_cooldowns_locked` (dọn định kỳ tránh phình dict 24/7), `_rollback_cooldown_locked` / `_rollback_cooldown` (chỉ hoàn tác nếu timestamp lưu vẫn khớp đúng `reserved_mono` — chống ghi đè đặt chỗ mới).
- `_redact_token(text)` (che cả token gốc, URL-encoded và regex `/bot***/`), `_sanitize_md_code(value)` (thay `` ` `` và xuống dòng tránh hỏng Markdown), `_prune_old_snapshots_if_needed()` (giữ tối đa `1,000` ảnh `fall_person*.jpg` mới nhất trong `alerts/`).
- **`trigger_alert(...)` (Giao dịch 2 pha an toàn):**
  1. Kiểm tra hữu hạn mọi tham số *trước* khi vào khóa lock.
  2. Pha lock 1: kiểm cooldown 60s; nếu hợp lệ thì đặt chỗ ngay `reserved_mono` (chặn khung kế tiếp bắn trùng).
  3. Ngoài lock: nén JPEG ngay trên caller thread (`< 1 ms`); lỗi thì rollback cooldown.
  4. Pha lock 2: kiểm worker còn sống và chưa đóng → `put_nowait(payload)`; đầy queue thì rollback cooldown.
  5. Sau khi đẩy vào queue thành công mới ghi file ảnh ra đĩa `alerts/` (tránh sinh ảnh mồ côi) và dọn ảnh cũ mỗi 50 lần.
- `_build_caption(payload)`: tạo tiêu đề riêng cho `FALL` / `PIT_FALL` / `OCCLUDED_FALL`, cắt `extra_note` tối đa 400 ký tự *trước* khi bọc backtick, và tự rút gọn `source_label` đảm bảo luôn `<= 1024` ký tự theo giới hạn API Telegram.
- `_send_telegram_photo(payload)`: hỗ trợ dry-run khi chưa cấu hình `.env`; khi gửi thật có vòng retry 2 lần — tự chờ `Retry-After` với HTTP **429** và `0.25s` với HTTP **5xx**; bất kỳ lỗi mạng/4xx/hết retry nào đều **rollback cooldown** để khung sau gửi lại ngay.
- `_worker_loop()` & `close(drain_timeout=5.0)`: worker rút hàng đợi, tự format traceback và chạy `_redact_token` thay vì `logger.exception` để không bao giờ lộ token; `close()` xả hết hàng đợi đang chờ trước khi dừng.

---

### 2.10 `visualizer.py` (673 dòng) — Vẽ HUD 6 Trạng thái, Skeleton, Sparkline & 4K Scaling

**Vai trò:** Bộ vẽ giao diện OpenCV không trạng thái (*stateless*) hỗ trợ từ khung nhỏ `160×120` đến camera CCTV `4K`.

#### Hằng số & 7 Hàm
- `COCO_SKELETON_EDGES` (16 xương nối 17 khớp) & `STATUS_COLORS` (màu BGR cho 8 trạng thái `PersonStatus`).
- `_importance_to_bgr(score)`: ánh xạ tuyến tính `[0..1]` từ xanh lơ `(230,220,60)` → vàng `(40,235,250)` → đỏ nóng `(30,35,255)`.
- `_compute_ui_scale(w_img, h_img)`: trả `1.0` ở `≤ 1280×720`, phóng mượt lên tối đa `2.5` ở độ phân giải 1080p/3.4K/4K.
- `draw_person_skeleton(...)`: vẽ 16 xương và 17 khớp (bỏ khớp `< 0.20` hoặc tọa độ vượt biên chống tràn số nguyên OpenCV); ở chế độ `--explain-hud` tự đổi bán kính và màu từng khớp theo `joint_importance`.
- `_draw_attention_sparkline(...)`: vẽ biểu đồ cột bán trong suốt 30 bước Temporal Attention ngay dưới thanh xác suất, làm nổi bật bước `argmax` màu đỏ cam.
- `_fit_text_to_width(...)`: dùng tìm kiếm nhị phân `O(log L)` cắt chuỗi + `"..."` vừa khít pixel.
- `_draw_roi_and_obstacles(...)`: vẽ đa giác `hazard_zones` (đỏ cam), `safe_exit_zones` (xanh dương) và mask polygon/bbox vật cản từ `HeavySceneGuard` (phân biệt xe đang chạy vs xe đứng yên).
- **`render_frame_overlay(...)`:** Vẽ theo đúng **5 lớp từ dưới lên**:
  1. Lớp 1: ROI & Vật cản môi trường.
  2. Lớp 2: Từng người — Skeleton → Bounding box → Thanh xác suất + vạch trắng ngưỡng `threshold` → Sparkline Attention (khi bật `--explain-hud`) → Nhãn trạng thái chống cắt mép.
  3. Lớp 3: Hồng tâm đỏ + chữ thập trắng cho các `VanishedAlertMarker` (`PIT_FALL` / `OCCLUDED_FALL`).
  4. Lớp 4: Banner đỏ `"ALERT: ..."` góc trên-phải (tự động thu cỡ chữ 2 mức hoặc xếp xuống dưới HUD nếu khung hình hẹp `< ~520px` để không bao giờ đè chữ).
  5. Lớp 5: Bảng HUD bán trong suốt góc trên-trái (FPS, số track, thiết bị/backend/scene, nguồn/ngưỡng, trạng thái Telegram).

---

### 2.11 `export_edge.py` (509 dòng) — Xuất ONNX FP32/INT8 & TensorRT FP16/FP32

**Vai trò:** Đóng gói mô hình PyTorch (đơn hoặc Ensemble 9 models) sang ONNX FP32, ONNX INT8 và TensorRT `.engine`, kèm kiểm chứng sai số số học chặt chẽ.

- **`UnifiedEdgeExportModule(nn.Module)`:** Gộp toàn bộ thành viên ensemble (biến đổi affine `scale_k, shift_k`, `inv_temp_k = 1/T_k`, `weight_k`, weighted probs & weighted attention) vào 1 đồ thị ONNX duy nhất `input (B, T, 108) → (probs (B,), attn_weights (B, T))`.
- `_build_sidecar_dict`, `_set_onnx_meta_prop`, `_extract_embedded_onnx_meta_json`: tạo 16 trường metadata và nhúng/trích `fall_meta_json` trực tiếp bên trong file `.onnx`.
- `quantize_onnx_int8(...)`: lượng tử hóa động `QUInt8` bằng `onnxruntime.quantization.quantize_dynamic`, tự bảo toàn cả embedded metadata và `<stem>_int8.meta.json`.
- `export_classifier_onnx(...)`: chạy `torch.onnx.export(..., dynamo=False, opset_version=17)` với trục động `batch`, kiểm định đồ thị bằng `onnx.checker`, và **so khớp số học trên 32 mẫu ngẫu nhiên** (ép `max_prob_diff < 1e-4` và `max_attn_diff < 1e-4`, sai là raise `AssertionError`).
- `export_classifier_tensorrt(...)`: tự thích ứng **TensorRT 8 / 9 / 10.x** (xử lý `EXPLICIT_BATCH`, `set_memory_pool_limit` vs `max_workspace_size`, `build_serialized_network` vs `build_engine`), cấu hình Optimization Profile `min=1 / opt=4 / max=32`, sao chép `.meta.json` đi kèm.
- `export_yolo_edge(...)` & `main()`: xuất YOLO `.onnx`/`.engine` và giao diện dòng lệnh đầy đủ.

---

### 2.12 `benchmark_edge.py` (426 dòng) — Đo Độ trễ, Thông lượng & Sai số Số học

**Vai trò:** Đo chuẩn hóa độ trễ (`mean / p50 / p95 / p99 ms`), thông lượng (`windows/s`, `FPS`), kích thước file (MB) và sai số `max_diff` so với PyTorch FP32 CPU.

- `_sync_device` & `_sync_classifier`: gọi `torch.cuda.synchronize()` / `torch.mps.synchronize()` (kể cả lazy MPS bên trong Cascade) để đo đúng thời gian hoàn thành thực của GPU.
- `_compute_artifact_size_mb`: tính tổng dung lượng file có khử trùng đường dẫn (cho Cascade nhiều file).
- `benchmark_classifier(...)`: chạy warmup rồi đo `iters` vòng lặp trên batch `(1, 4, 8)` cố định seed `123`, tính đầy đủ phân vị và sai số đối chiếu `ref_probs_by_bs`.
- `benchmark_yolo_models(...)`: đo tốc độ YOLO `.pt`/`.onnx`/`.engine` trên khung `1280×720`.
- `_resolve_artifact_siblings`, `format_markdown_table`, `run_benchmark` (chạy tuần tự tối đa 6 backend gồm cả `AdaptiveCascade (auto)`), và `main()` CLI.

---

### 2.13 `explainability.py` (911 dòng) — SHAP, Integrated Gradients & Phân tích Lỗi Offline

**Vai trò:** Phân tích giải thích định lượng sau huấn luyện (chạy an toàn headless nhờ `matplotlib.use("Agg", force=True)`) để trả lời *vì sao mô hình kết luận Ngã hay Báo giả*.

- **Hằng số:** `COCO_JOINT_NAMES` (17 khớp), `FEATURE_GROUP_SLICES` (10 nhóm phủ kín `[0:108]`), `_CANONICAL_COCO_XY` (tọa độ xương chuẩn vẽ heatmap).
- **`_ClassifierProbWrapper(nn.Module)`:** Bọc single/ensemble PyTorch trả về xác suất `(B, 1)` tương thích `shap.GradientExplainer` và `torch.autograd.grad`.
- `_metas_compatible` & `_resolve_pytorch_classifier`: tự tìm model PyTorch gốc có thể lấy đạo hàm (chủ động **bỏ qua** `*_int8.onnx` vì trọng số INT8 khác FP32).
- `_sanitize_windows_3d` & `_resolve_baseline_array`: chuẩn hóa mảng 3D và baseline.
- **`_compute_blackbox_integrated_gradients(...)`:** Fallback **không phụ thuộc kiến trúc (model-agnostic)** cho ONNX INT8 / TensorRT không có `.pt` — ước lượng gradient không chệch bằng nhiễu đối xứng **Antithetic Rademacher** ($v \in \{-1, +1\}$, công thức SPSA) dọc đường nội suy Integrated Gradients.
- **`compute_integrated_gradients(...)`:** Tính Integrated Gradients chính xác bằng `torch.autograd.grad` (bọc trong `torch.backends.cudnn.flags(enabled=False)` để tránh lỗi backward cuDNN LSTM khi `.eval()`).
- **`compute_shap_attributions(...)`:** Mặc định gọi `shap.GradientExplainer` trên tối đa 128 mẫu nền; tự fallback mượt về `compute_integrated_gradients` nếu thiếu gói `shap` hoặc phát sinh NaN.
- `aggregate_feature_group_importance` & `aggregate_joint_importance`: tổng hợp tỷ lệ `%` đóng góp của 10 nhóm đặc trưng và tầm quan trọng 17 khớp COCO.
- 3 hàm vẽ báo cáo: `plot_temporal_attention_case` (Attention 30 bước + góc thân/aspect/vận tốc), `plot_feature_group_shap` (biểu đồ thanh ngang, hỗ trợ so sánh đôi v2 vs v4), `plot_coco_joint_heatmap` (bản đồ nhiệt 17 khớp giải phẫu).
- `run_error_explanation_suite(...)`: chạy trọn gói — chia 4 nhóm `TP`, `FP`, `FN`, `TN_hard`, vẽ hình từng ca, vẽ SHAP chung & SHAP riêng cho nhóm lỗi `FP` (`shap_fp_errors_only.png`), lưu `explainability_summary.json`.
- `_make_demo_pose`, `_build_synthetic_demo_windows`, `_mask_legs`, `_json_safe`, `main()`: bộ sinh 5 kịch bản xương tổng hợp (ngã ngang, ngã che chân, ngồi nhanh, nằm chậm, cúi sâu) để chạy demo CLI độc lập.

---

## 3. Giải thích Chi tiết Gói Huấn luyện `training/` & Notebook v4

### 3.1 `training/__init__.py` (70 dòng) — Cổng xuất gói `training`
**Vai trò:** Xuất công khai 29 biểu tượng (config, registry, augmentations, datasets, losses, trainer) qua `__all__` để notebook và test chỉ cần `from training import ...`.

---

### 3.2 `training/config.py` (171 dòng) — Cấu hình Huấn luyện & Auto-Tune GPU
**Vai trò:** Tập trung toàn bộ siêu tham số huấn luyện thành 3 dataclass và tự động tinh chỉnh batch/LR theo phần cứng CUDA.

- **`AugmentationConfig`:** Các xác suất và biên độ của 7 phép tăng cường (`p_flip=0.5`, `p_roll=0.5 / ±18°`, `p_perspective=0.5 / sx∈[0.82,1.22], sy∈[0.75,1.25], shear±0.12`, `p_speed=0.5 / [0.7,1.4]`, `p_frame_drop=0.25 / max 2`, `p_occlusion=0.5`, `p_jitter=0.6 / xy=0.012, conf=0.04`).
- **`LossHNMConfig`:** `loss_type="asymmetric_focal"`, `focal_alpha=0.35`, `focal_gamma_pos=1.5`, `focal_gamma_neg=2.5`, `label_smoothing=0.02`; Level A OHEM (`top_ratio=0.35`, `hard=2.0`, `easy=0.5`); Level B Epoch HNM (`start_epoch=4`, `refresh_every=2`, `prob_thresh=0.25`, `boost_scale=3.0`, `max_boost=4.0`); hiệu chuẩn (`use_temperature_scaling=True`, `threshold_beta=1.0`, `min_val_event_recall=0.96`).
- **`TrainConfig`:** Cấu hình mô hình (`model_name`, `hidden`, `dropout`, `model_kwargs`), chia fold (`outer_seed=42`, `5-fold`, `seeds`), tối ưu (`epochs=45`, `patience=8`, `lr=1e-3`, `weight_decay=1e-3`, `grad_clip=1.0`, `scheduler="cosine"`, `warmup_epochs=2`, `use_ema=True / 0.995`, `use_amp=True`, `checkpoint_cache_dir`), và trọng số cân bằng 9+ nguồn (`source_target_weights`, `epoch_samples=100000`, `target_pos_ratio=0.30`).
- **`auto_tune_config_for_gpu(cfg)`:** Nếu phát hiện GPU `≥ 20 GB VRAM` & `≥ 6 CPU` (L4/A100/Blackwell) → nâng `batch_size=256`, chỉnh `lr` theo quy tắc căn bậc hai `min(lr*sqrt(256/old_bs), 2.5e-3)`, `eval_batch_size=1024`, `num_workers=4..8`; nếu `≥ 14 GB` (T4) → `batch_size=128`, `eval_batch_size=512`, `num_workers=2..4`.

---

### 3.3 `training/models.py` (108 dòng) — Model Registry Đa Kiến trúc
**Vai trò:** Chuẩn hóa giao diện plug-in cho các kiến trúc chuỗi thời gian.

- `BaseFallSequenceModel(nn.Module, ABC)`: hợp đồng trừu tượng yêu cầu `forward(x) → (B,)` và `forward_with_attention(x) → ((B,), (B, T))`.
- `MODEL_REGISTRY`, `register_model(name)` (decorator), `list_registered_models()`, `build_model(model_name, ...)`: đăng ký sẵn 3 builder `_build_improved_bilstm`, `_build_stgcn`, `_build_skeleton_transformer` gọi trực tiếp các class từ `model.py` để bảo đảm **100% cùng kiến trúc giữa training và inference**.

---

### 3.4 `training/losses.py` (194 dòng) — Asymmetric Focal Loss, OHEM, Temperature Scaling & Thresholding
**Vai trò:** Xử lý mất cân bằng dữ liệu cực đoan (`1 : 14.4`) theo hướng **triệt báo giả (Precision)** mà không đánh rơi **Event Recall**.

- **`AsymmetricFocalHNMWithLogitsLoss(nn.Module)`:**
  1. Áp dụng label smoothing $\tilde{y} = y(1-\varepsilon) + 0.5\varepsilon$ ($\varepsilon = 0.02$).
  2. Tính Focal Loss bất đối xứng (dùng nhãn cứng $y$ cho $p_t, \alpha_t, \gamma_t$):
     $$L_i = \alpha_{t,i} \cdot (1 - p_{t,i})^{\gamma_{t,i}} \cdot \text{BCE}(z_i, \tilde{y}_i)$$
     với $\alpha=0.35$ (mẫu âm có trọng số nền $0.65$), $\gamma_+=1.5$, $\gamma_-=2.5$ (ép mạnh mẫu âm khó).
  3. **Level-A OHEM-lite** (không lan truyền đạo hàm lên trọng số): trong từng mini-batch, chọn top `35%` mẫu âm có xác suất báo giả cao nhất nhân trọng số **`2.0×`**, các mẫu âm dễ còn lại hạ xuống **`0.5×`**, mẫu dương giữ nguyên **`1.0×`**.
- **`TemperatureScaler(nn.Module)`:** Tối ưu duy nhất 1 tham số `log_temp` (kẹp $T \in [0.25, 10.0]$) bằng **L-BFGS** tối thiểu hóa NLL trên tập Validation (`fit`), sau đó tính xác suất hiệu chuẩn $\sigma(z / T)$ (`predict_proba`).
- `_compute_event_recall(y, probs, thr, groups)`: tỷ lệ nhóm video có ngã được phát hiện ít nhất 1 cửa sổ dương.
- **`choose_threshold_precision_aware(y, probs, groups, beta=1.0, min_event_recall=0.96)`:** Tính đường cong Precision–Recall, xếp hạng ứng viên theo $F_\beta$ giảm dần, duyệt top 200 ngưỡng trong `[0.05, 0.95]` và chọn ngưỡng đầu tiên (F1 cao nhất) thỏa mãn **`Event Recall >= 0.96`**.
- `sweep_thresholds_by_beta(...)`: quét bộ 5 mức `beta = (0.5, 1.0, 1.25, 1.5, 2.0)` phục vụ phân tích Pareto.

---

### 3.5 `training/augmentations.py` (344 dòng) — Tăng cường Dữ liệu Chuẩn Hình học 2D
**Vai trò:** Tăng khả năng tổng quát hóa ngoài miền (OOD) bằng cách biến đổi khung xương trong **không gian 2D đẳng hướng thực** trước khi tính lại 108 đặc trưng, đảm bảo tọa độ, vận tốc, `aspect` và `torso_angle` luôn khớp vật lý 100%.

| Hàm | Công thức / Cơ chế chi tiết |
| :--- | :--- |
| `raw52_to_aspect_kpts(raw_seq)` | Khôi phục tọa độ đẳng hướng tỷ lệ thực từ 52-D: $X = (x_n - 0.5)\cdot a$, $Y = y_n - 0.5$ (đưa cả 2 trục về cùng mẫu số $h$). |
| `aspect_kpts_to_raw52(coords, conf, valid)` | Biến đổi ngược dạng **vector hóa toàn mảng** (nhanh hơn ~15× so với vòng lặp từng frame) khớp bit-for-bit với `features.normalize_frame`. |
| `_temporal_speed_warp(coords, conf, valid, speed_factor, center_frac)` | Co giãn trục thời gian quanh `center` theo `speed ∈ [0.70, 1.40]` bằng nội suy tuyến tính có **mặt nạ chống che khuất** (chỉ nội suy khi cả 2 frame lân cận đều hợp lệ, không bao giờ kéo khớp về `(0, 0)`). |
| `apply_domain_augmentation(raw_seq, cfg, rng)` | Chuỗi **7 phép biến đổi ngẫu nhiên**: (1) Lật ngang đổi khớp trái↔phải (`LEFT_RIGHT`); (2) Co giãn tốc độ `0.7×–1.4×`; (3) Xoay camera roll `±18°`; (4) Phối cảnh `sx, sy` + cắt ngang `shear_x`; (5) Che khuất có cấu trúc 3 chế độ (cuối cửa sổ / mất chân-hông / mất nửa bên) luôn giữ `≥ 4` khớp; (6) Giả lập rớt hoặc kẹt 1–2 frame; (7) Nhiễu Gaussian tọa độ `σ=0.012` & conf `σ=0.04` (không làm lật mặt nạ visibility). |
| `project_3d_skeleton_view(...)` | Tiện ích tùy chọn chiếu khung xương 3D `(T, 17, 3)` của SAFER sang góc nhìn mới `(azimuth, elevation)` bằng phép chiếu pinhole. |

---

### 3.6 `training/datasets.py` (310 dòng) — Memmap Dataset & Source-Balanced HNM Sampler
**Vai trò:** Đọc `303,760` cửa sổ tiết kiệm RAM và điều phối lấy mẫu cân bằng đa nguồn + Level-B HNM.

- **`RawMemmapFallDataset(Dataset)`:** Đọc từng cửa sổ `(30, 52)` từ memmap đĩa, chạy `apply_domain_augmentation` (khi `train=True`), tính `build_features` → 108-D, chuẩn hóa `(x - mean)/std`, sanitize non-finite.
- **`DynamicSourceHNMSampler(Sampler)`:**
  - `__init__`: chia trọng số theo `source_target_weights` (cắt thế độc tôn 95% của SAFER), sau đó **tái chuẩn hóa khối lượng dương/âm toàn cục** để giữ chính xác `target_pos_ratio = 0.30` ngay cả khi có các nguồn chỉ chứa mẫu âm (`vn_traffic`, `outdoor_street`).
  - `update_hard_negatives(...)`: **Level-B Curriculum Epoch HNM** — với mọi mẫu âm (`y==0`) có xác suất báo giả $p_i \ge 0.25$, nhân hệ số $m_i = \text{clip}(1 + 3 p_i^2, 1.0, 4.0)$ rồi tái chuẩn hóa lại tỷ lệ dương/âm `0.30 / 0.70`.
  - `__iter__`: lấy mẫu có hoàn lại với seed xác định theo từng epoch (`seed + epoch * 9973`).
- `compute_mean_std_from_raw_chunked(...)`: tính `(mean, std)` 108 chiều theo từng lô `10,000` mẫu bằng `float64` (hỗ trợ có trọng số theo `sampler.base_weights` để thống kê phản ánh đúng phân phối huấn luyện đã cân bằng).
- `merge_sources_to_raw_memmap(...)`: ghép nhiều nguồn vào 1 file `.npy` memmap 52-D duy nhất, tiết kiệm ~50% RAM/ổ đĩa.

---

### 3.7 `training/trainer.py` (1.240 dòng) — Vòng lặp Huấn luyện Multi-Seed & Multi-Architecture
**Vai trò:** Điều phối toàn bộ huấn luyện, EMA, AMP, tự động lưu/khôi phục từng seed trên Google Drive, ghép **Heterogeneous Ensemble 9 models** và chấm điểm OOD End-to-End với Anti-ADL.

- **`ModelEMA`:** Bản sao trọng số trượt mũ với hệ số decay tăng dần lúc khởi đầu $\text{eff\_decay} = \min(\text{decay}, \frac{1+\text{step}}{10+\text{step}})$ giúp hội tụ mượt trên dữ liệu OOD.
- `_resolve_amp_dtype` (ưu tiên `bfloat16` trên L4/A100/Blackwell, fallback `float16` trên T4), `_atomic_torch_save` (ghi `.tmp` rồi `os.replace` chống hỏng file Drive nếu mất mạng), `predict_logits`, `sigmoid_np`, `_clean_json`.
- `compute_metrics_dict` & `evaluate_detailed`: tính đầy đủ PR-AUC, ROC-AUC, Precision, Recall, F1, FPR, Event Recall, ADL video FA cho tổng thể, từng nguồn dữ liệu, và 3 mức che khuất (`<0.35`, `0.35–0.65`, `≥0.65`).
- `_extract_positive_segments(labels)` & **`evaluate_ood_with_anti_adl(...)`:** Phát lại từng frame pixel của 30 video SAFER Non-Lab qua một `MultiPersonFallTracker` mới tinh, rồi khớp các frame cảnh báo với **từng phân đoạn ngã liên tiếp (`±60` frame)** — khắc phục triệt để lỗi đo cũ trên video nhiều lần ngã.
- **`train_single_seed(...)`:** Chạy 1 seed với `DynamicSourceHNMSampler`, weighted chunked `(mean, std)`, `AsymmetricFocalHNMWithLogitsLoss`, `AdamW`, Linear Warmup + Cosine Annealing, AMP (`GradScaler` chỉ dùng cho `fp16`), `ModelEMA` (so sánh Validation PR-AUC giữa model sống và EMA để giữ bản tốt hơn), Level-B HNM mỗi 2 epoch từ epoch 4, Early Stopping, rồi fit `TemperatureScaler` và chọn ngưỡng precision-aware.
- **`run_multiseed_experiment(...)`:** Chia `5-fold StratifiedGroupKFold (seed=42)` ngoại vòng theo `(source × label)` nhóm theo `groups` (chống rò rỉ dữ liệu & cố định cùng tập Test cho mọi kiến trúc); chạy các seed với **atomic Drive resume** (bỏ qua seed đã có cache hợp lệ); ghép ensemble đồng kiến trúc (`median` ngưỡng), lưu `<prefix>_best.pt`, `<prefix>_ensemble.pt` và `<prefix>_report.json`.
- **`run_multi_architecture_benchmark(...)`:** Chạy lần lượt 3 kiến trúc (`improved_bilstm`, `stgcn`, `skeleton_transformer`), tính trọng số hợp nhất tỷ lệ theo Validation PR-AUC trung bình (`0.3331 / 0.3411 / 0.3257`), tính ngưỡng tổng $\tau_{\text{hetero}} = \sum_a w_a \tau_a = 0.5582$, đóng gói 9 thành viên vào **`fall_v4_hetero_ensemble.pt`**, chạy OOD Anti-ADL và xuất bảng so sánh `v4_multi_arch_benchmark.json`.

---

### 3.8 `training/extract_public_datasets.py` (1.632 dòng) — Bộ Tải & Trích xuất 9+ Bộ Dữ liệu
**Vai trò:** Chuẩn hóa mọi bộ dữ liệu công khai (CSV, `.pkl`, `.avi`, `.mp4`, thư mục ảnh) về chung 1 định dạng `.npz` 52-D bằng đúng `features.normalize_frame`.

- **Hàm nền tảng & Chống crash:**
  - `_pad_seq_and_labels` & `slice_sequence_to_windows`: lấy mẫu `::frame_stride`, cắt cửa sổ trượt `seq_len=30, step=15`, bỏ cửa sổ rỗng và cửa sổ ranh giới mơ hồ (`1..4` frame ngã; cần `≥ 5` frame mới gán `y=1`).
  - `_select_primary_person_kpts`: chọn người có độ tin cậy khớp trung bình cao nhất.
  - **`_probe_video_wh` + `_read_exact` + `_iter_video_frames_safe`:** Giải mã video qua tiến trình con `ffmpeg -an -sn -dn` (tắt hẳn giải mã âm thanh) truyền ảnh BGR qua stdout pipe → **triệt tiêu lỗi tràn heap C++ `mp3float`** trong file `.avi` của tập Le2i.
  - `extract_video_raw52` (batched YOLO11-Pose `batch_size=16` chỉ trên khung chia hết cho `frame_stride`), `extract_image_folder_raw52`, `_probe_video_fps`, `load_npz_cache`, `_download_url_to_file`, `_list_hf_dataset_files`.
- **Trích xuất 9+ nguồn dữ liệu:**
  1. **Kaggle CSV:** `_read_kpts_csv`, `_pad_or_sample`, `load_kaggle_raw`.
  2. **SAFER (.pkl):** `safer_pkl_to_windows` (gộp mọi góc máy chung 1 group bằng regex bỏ `_d\d+/_Camera_\d+/_cam\d+`) & `safer_pkl_to_video_sequences` (xuất tọa độ pixel đầy đủ cho OOD Anti-ADL).
  3. **OCCU:** đọc trực tiếp bằng `load_npz_cache`.
  4. **Le2i:** `download_le2i_kaggle`, `parse_le2i_annotation`, `_find_le2i_annotation_for_video`, `extract_le2i_to_npz`.
  5. **URFD:** `download_urfd_official`, `parse_urfd_fall_csv`, `extract_urfd_to_npz` (gộp `cam0`/`cam1` vào cùng group `urfd:<fall-XX|adl-XX>`).
  6. **CAUCAFall:** `download_caucafall_hf`, `extract_caucafall_to_npz` (nhóm chặt theo `Subject.1..10`).
  7. **GMDCSA-24:** `download_gmdcsa24_github`, `parse_gmdcsa24_fall_intervals`, `_load_gmdcsa_csv_map`, `extract_gmdcsa24_to_npz`.
  8. **Outdoor Street (`HumynLabs/Street-videos`) & Vietnam Traffic CCTV Đà Nẵng (`nhthau/CCTV-giao-thong-da-nang`) & Custom Hanoi (`custom_vn`):**
     - `download_hf_outdoor_street_videos`, `extract_outdoor_street_to_npz`, `download_vn_traffic_cctv_hf`, `extract_vn_traffic_to_npz`, `extract_custom_outdoor_folder_to_npz`.
     - Lõi trích xuất đa người ngoài trời **`extract_multiperson_outdoor_tracks_raw52`** (cùng `_compute_raw52_torso_angle_and_aspect`, `_reset_pose_tracker`): chạy ByteTrack tách từng người, lọc chất lượng (`≥ 20` bước, `≥ 6` khớp hợp lệ, `mean_conf ≥ 0.30`), và **loại bỏ cửa sổ nằm sụp bất thường** (`≥ 2` bước `angle ≥ 1.10 & aspect ≥ 1.30` hoặc `aspect ≥ 1.65`, hoặc `max(aspect) ≥ 1.75`) để không bao giờ trộn nhầm tai nạn thật vào nhãn Hard Negative `y = 0`.
- `main()`: CLI trích xuất từng bộ dữ liệu độc lập (`--dataset`, `--download`, `--max-videos`, …).

---

### 3.9 `fall_detection_v4_train.ipynb` (13 Cell) — Notebook Huấn luyện Colab Pro / Blackwell

| Cell | Loại | Nhiệm vụ chính |
| :---: | :---: | :--- |
| **0–1** | Markdown | Giới thiệu 4 trụ cột nâng cấp v4 và tiêu đề Mục 1. |
| **2** | Code | Cài thư viện (`ultralytics`, `lap`, `onnx`, `shap`, `onnxruntime-gpu`…), mount Google Drive, đồng bộ mã nguồn GitHub (`main`), kiểm tra GPU/VRAM/`ffmpeg`. |
| **3–4** | MD + Code | Bật/tắt 9+ nguồn dữ liệu, nạp `HF_TOKEN`, khai báo thư mục cache Drive v2/v3/v4, khởi tạo `BASE_CFG = TrainConfig(seeds=(42,102,202), epochs=45, epoch_samples=120000, auto_tune_hardware=True)` và xem trước thông số auto-tune GPU. |
| **5–6** | MD + Code | Tải/trích xuất các `.npz` còn thiếu lên Drive, nạp toàn bộ 9 nguồn, ghép thành memmap 52-D `/content/temp_raw_v4/X_raw_all.npy` (`303,760` cửa sổ), in thống kê từng nguồn và nạp tập OOD `SAFER Non-Lab` (`30` video). |
| **7–8** | MD + Code | Chạy `run_multi_architecture_benchmark` cho 3 kiến trúc × 3 seeds = 9 models → tạo `fall_v4_hetero_ensemble.pt`, sao lưu ngay lên Google Drive và in bảng so sánh Ablation kèm dòng `v2_baseline`. |
| **9–10** | MD + Code | Chạy `run_error_explanation_suite` (SHAP + Attention + COCO-17 heatmap) trên tập OOD cho `ST-GCN`, `Skeleton Transformer` và `Heterogeneous Ensemble`. |
| **11–12** | MD + Code | Xuất toàn bộ sang ONNX FP32, ONNX INT8 và TensorRT FP16 (`export_edge.py`), chạy `run_benchmark` tạo `edge_benchmark_v4.json`, đồng bộ trọn gói về `MyDrive/fall_detection_v4/`. |

---

## 4. Công cụ So sánh, File Cấu hình & Hệ thống Kiểm thử `tests/`

### 4.1 `scripts/compare_v2_vs_v4_video.py` (868 dòng) — So sánh Trực tiếp v2 vs v4 trên Video Thực

**Vai trò:** Chạy headless nhiều profile (`legacy-v2`, `auto`, `accurate`, `fast`, `ultra-fast`) tuần tự qua chính `FallDetectionEngine` trên cùng một video mà **không sửa mã nguồn sản xuất**, đo thời gian/FPS/độ trễ/cảnh báo/tỷ lệ leo thang `Cascade Esc%`, in bảng so sánh, xuất JSON và ghép video lưới side-by-side.

| Hàm | Vai trò & Điểm kỹ thuật đáng chú ý |
| :--- | :--- |
| `parse_profile_list` | Phân tích danh sách profile cách nhau dấu phẩy (hoặc `"all"`), chuẩn hóa alias `all-in-one → auto`, khử trùng giữ đúng thứ tự. |
| `resolve_profile_checkpoint_for_comparison` | **Khóa chống so sánh nhầm v2 với chính v2:** khác với `main.py`, nếu profile v4 thiếu trọng số thì trả `(None, skip_reason)` thay vì âm thầm trỏ về `fall_bilstm_v2.pt`. |
| `_parse_video_source` & `_build_engine_config` | Kiểm tra nguồn video; dựng `SystemConfig` headless (tắt cửa sổ, tắt Telegram) và giữ nguyên quy tắc override Auto-HD như `main.py`. |
| `run_profile_benchmark` | Bọc đo thời gian classifier bằng cờ chống đếm lặp `in_clf_call`, và gắn wrapper lên `fall_tracker.process_detections` bằng **`types.MethodType`** (giữ đúng `__self__` là `MultiPersonFallTracker` để `main.py` vẫn truyền đủ `scene_guard`/`roi_manager`!). Ghi nhận `wall_fps`, `effective_fps`, `avg_classifier_latency_ms`, `alert_type_counts` và `cascade_stats`. |
| `_format_alert_breakdown`, `format_comparison_table`, `_json_safe` | Định dạng cột `FALL/OCCLUDED_FALL/PIT_FALL`, in bảng 12 cột căn lề chuẩn, chuyển an toàn NumPy/NaN/Inf sang JSON chặt (`allow_nan=False`). |
| `_safe_video_dim`, `_fit_tile_preserve_aspect`, `_draw_tile_header`, `render_side_by_side_video` | Letterbox/pillarbox giữ đúng tỷ lệ khung hình không méo, thêm dải tiêu đề 56px trên mỗi ô (tự co chữ chống tràn), ghép lưới (`1×2`, `1×3`, `2×2`, `3×2`), đồng bộ giữ khung cuối nếu độ dài clip hơi lệch và xóa file rỗng nếu ghi 0 frame. |
| `build_arg_parser` & `main` | Định nghĩa 15 cờ CLI, quản lý thư mục tạm bằng `TemporaryDirectory`, fallback về `legacy-v2` nếu chưa tải v4, xuất bảng + JSON + video ghép. |

---

### 4.2 Các File Cấu hình & Phụ thuộc

| File | Vai trò chi tiết |
| :--- | :--- |
| **`bytetrack_fall.yaml`** | Cấu hình ByteTrack tinh chỉnh cho bài toán té ngã: hạ `track_high_thresh=0.18`, `track_low_thresh=0.15`, `new_track_thresh=0.18` (so với mặc định `0.25`) và tăng `track_buffer=45` khung, `match_thresh=0.8`, `fuse_score=True` để giữ bám vết tốt hơn khi người ngã mờ, nhỏ hoặc bị khuất một phần. |
| **`configs/hanoi_street_roi.example.json`** | Mẫu khai báo vùng ROI tọa độ chuẩn hóa `[0..1]` (`schema_version=1`) gồm `hazard_zones` (miệng hố ga vỉa hè, hố đào thi công), `safe_exit_zones` (lối xuống hầm đi bộ, cầu thang), và `ignore_zones` (biển quảng cáo, tán cây, giá đèn). |
| **`requirements.txt`** | 7 thư viện chạy runtime cốt lõi: `torch>=2.1.0`, `ultralytics>=8.3.0`, `lap>=0.5.12` (bắt buộc cho ByteTrack), `onnxruntime>=1.18.0`, `opencv-python>=4.8.0`, `numpy>=1.24.0`, `requests>=2.31.0`. |
| **`requirements-edge.txt`** | 8 thư viện mở rộng cho export ONNX/INT8, Explainability và huấn luyện v4 (`onnx`, `onnxruntime`, `onnxscript`, `shap`, `matplotlib`, `scikit-learn`, `pandas`, `tqdm`). |
| **`.env.example`** | Mẫu biến môi trường cho `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, tùy chọn `OPENCV_FFMPEG_CAPTURE_OPTIONS` và `HF_TOKEN`. |
| **`models/v4/README.md`** | Danh mục 13 file trọng số sản xuất v4 (`80.23 MB`, không đưa vào Git), mã kiểm tra `SHA256`, ngưỡng hiệu chuẩn và lệnh `rsync` khôi phục từ Google Drive. |

---

### 4.3 Thư mục `tests/` — Hệ thống Kiểm thử Tự động (**17 file · 618 `pytest` + 5 `verify_pipeline.py`**)

| File Test | Số test | Vai trò kiểm chứng |
| :--- | :---: | :--- |
| `tests/conftest.py` | Fixtures | Bộ sinh khung xương sinh cơ học & video pixel giả lập dùng chung cho toàn bộ suite. |
| `tests/verify_pipeline.py` | 5 suites | Kiểm chứng độc lập 5 bước: nạp checkpoint, bit-exact feature parity (`0.00e+00`), Anti-ADL đa người, Telegram + cooldown 60s, chạy `FallDetectionEngine` trên video pixel thật. |
| `tests/test_inference_pipeline.py` | 8 | Suy luận đầu-cuối trên chuỗi khớp xương mẫu và video pixel thực. |
| `tests/test_anti_adl_edge_cases.py` | 8 | Các bẫy ADL cơ bản: ngồi nhanh, cúi nhặt đồ, nằm chậm, phục hồi đứng dậy. |
| `tests/test_telegram_alert.py` | 6 | Mock HTTP Telegram API, gửi bất đồng bộ, cooldown 60s/người, chế độ dry-run. |
| `tests/test_partial_body_and_occlusion.py` | 22 | Ngã nửa thân trên (khuất chân sau bàn/giường), webcam ngực trở lên, che khuất nặng. |
| `tests/test_adversarial_adl_and_runtime.py` | 31 | Các bẫy ADL đối kháng (plank, yoga, ngả ghế, buộc dây giày, trở mình) và áp lực runtime. |
| `tests/test_audit_false_positives.py` | 37 | Kiểm toán báo động giả toàn diện: nhiễu khớp, tráo ID người ngủ, relink, đa người. |
| `tests/test_audit_missed_falls.py` | 26 | Kiểm toán bỏ sót té ngã: ngã dọc trục 3D, ngã lăn từ giường, ngã xe lăn, ngã mờ chuyển động. |
| `tests/test_audit_pipeline_runtime.py` | 50 | Kiểm toán độ bền pipeline: RTSP reconnect, che mật khẩu URL, token Telegram, Visualizer, Model loader. |
| `tests/test_swarm_false_positives.py` | 34 | Bộ săn lỗi báo giả đối kháng nâng cao (đa góc quay, nhiễu đồng hồ burst). |
| `tests/test_swarm_missed_falls.py` | 28 | Bộ săn lỗi bỏ sót ngã nâng cao (ngã hai nhịp, trượt chân, che khuất ngắn). |
| `tests/test_v3_improvements.py` | 14 | Focal Loss, 2-Stage HNM, Temperature Scaling, Domain Augmentation, `ffmpeg -an`, ONNX/INT8 parity, `--explain-hud`. |
| `tests/test_v4_sota_architectures.py` | 7 | `SkeletonStreamExtractor`, `STGCNFallNet`, `SkeletonTransformerFallNet`, Heterogeneous Ensemble ONNX + SHAP, 9 dataset extractors. |
| `tests/test_outdoor_and_pit_fall.py` | 38 | Toàn bộ kịch bản đường phố Hà Nội: `HeavySceneGuard`, `ROIZoneManager`, `PIT_FALL` (2A/2B/2C `rim-clipped sink`), `OCCLUDED_FALL` (3A/3B + far-side reemergence), **Nhánh 4A Crash-to-Ground**, Rider guard, Pre-Event Rescue Snapshot và 9 bộ test hồi quy SOTA Prediction Audit cho `anti_adl.py`. |
| `tests/test_v4_production_deployment.py` | 21 | Kiểm định sản xuất v4 All-in-One: 2-Stage Cascade (`0.00e+00` parity), Auto-MPS, `--scene auto`, Auto-HD `1920px`, 60→30 FPS decimation, tracking xe 2 bánh nhanh 5 Hz / chống nhiễu xe đỗ / bộ nhớ FPS thấp (`outdoor_guard.py`), smoke test `compare_v2_vs_v4_video.py`. |
| `tests/test_full_system_audit_regressions.py` | 28 | Khóa hồi quy mọi lỗi tinh vi phát hiện trong đợt Full-System Audit & SOTA Prediction Audit (NaN weight, per-member `mean`/`std`, pixel-space `torso_angle`, plank scale-floor, Cascade override/gate clamp, ONNX/TensorRT named outputs + batch chunking + static dims, TensorRT 10.x stream sync, blackbox IG, `.env` BOM, caption 1024 chars, snapshot pruning, multi-trial OOD). |

*(Lưu ý: tổng 618 test case thu được khi pytest mở rộng các hàm `@pytest.mark.parametrize` trong 16 file test trên.)*

---

## 5. Bộ 25 Câu Hỏi Vấn Đáp Trọng Tâm & Gợi Ý Trả Lời

### Nhóm A — Dữ liệu, Đặc trưng & Huấn luyện

**Câu 1: Tại sao nhóm dùng đặc trưng khung xương 108 chiều thay vì đưa thẳng ảnh RGB vào mạng 3D-CNN/Video Transformer?**
> **Trả lời:** Dùng khung xương COCO-17 từ YOLO11-Pose chuẩn hóa theo tight bbox (`features.py` → `normalize_frame`, `build_features`) giúp bất biến theo nền phòng, ánh sáng, quần áo, vị trí và khoảng cách camera, bảo vệ quyền riêng tư, và kích thước đầu vào chỉ `(30, 108)` nên chạy realtime trên CPU/Edge chỉ tốn `0.50–3.15 ms` (so với hàng trăm ms của 3D-CNN).

**Câu 2: Trong công thức tính `torso_angle` ở `features.py`, tại sao lại nhân `dx` với `aspect`?**
> **Trả lời:** Mở `features.py:build_features`: sau `normalize_frame`, tọa độ `x` đã bị chia cho bề rộng `w` và `y` bị chia cho chiều cao `h`. Vì vậy $\frac{S_x - H_x}{H_y - S_y} = \frac{\Delta x_{\text{px}}/w}{\Delta y_{\text{px}}/h}$. Nhân tử số với `aspect = w/h` sẽ triệt tiêu `w, h` để khôi phục đúng góc nghiêng thực trong hệ tọa độ pixel $\text{atan2}(|\Delta x_{\text{px}}|, \Delta y_{\text{px}})$.

**Câu 3: Làm sao đảm bảo tuyệt đối không bị rò rỉ dữ liệu (Data Leakage) giữa tập Train và Test khi gộp 9 bộ dữ liệu?**
> **Trả lời:** Mở `training/trainer.py:run_multiseed_experiment` và `training/extract_public_datasets.py`: mọi cửa sổ của cùng một cảnh quay đa góc máy (SAFER bỏ hậu tố `_Camera_X`, URFD gộp `cam0`/`cam1`, CAUCAFall nhóm theo từng người `Subject.1..10`) đều mang chung 1 `group_id`. Khi chia 5-fold dùng `StratifiedGroupKFold(seed=42)` phân tầng theo `source × label` và gom chặt theo `groups`, đảm bảo 100% cùng một video/người không bao giờ xuất hiện ở cả Train và Test.

**Câu 4: Tập SAFER chiếm tới 94.64% dữ liệu (`287,474 / 303,760` cửa sổ), làm sao mô hình không bị "học vẹt" theo SAFER mà quên 8 nguồn còn lại?**
> **Trả lời:** Mở `training/datasets.py:DynamicSourceHNMSampler`: mỗi nguồn được gán trọng số lấy mẫu mục tiêu riêng (`safer=0.26`, `kaggle=0.13`, `le2i=0.13`, `vn_traffic=0.07`, …), mỗi epoch lấy đúng `120,000` mẫu theo phân phối đó. Hơn nữa, hàm `compute_mean_std_from_raw_chunked` cũng tính `(mean, std)` theo đúng trọng số cân bằng này, và sampler tái chuẩn hóa khối lượng lớp dương về đúng `target_pos_ratio = 0.30` ngay cả khi có nguồn âm thuần (`vn_traffic`, `outdoor_street`).

**Câu 5: Khi huấn luyện với dữ liệu mất cân bằng 1 : 14.4, tại sao v4 bỏ `BCE + pos_weight` & ngưỡng `F2` của v2?**
> **Trả lời:** Ở v2, `pos_weight = √(neg/pos)` kết hợp tối ưu `F2` đẩy Recall lên rất cao nhưng làm Precision ngoài phòng lab tụt xuống `23.45%` (`1,513` FP). Ở v4 (`training/losses.py`), nhóm thay bằng **`AsymmetricFocalHNMWithLogitsLoss`** ($\alpha=0.35, \gamma_+=1.5, \gamma_-=2.5$) + **2-Stage HNM** (OHEM-lite trong batch `2.0×` + Epoch HNM $1+3p^2$) + **Temperature Scaling** + tối ưu ngưỡng theo **`F1` có ràng buộc `Event Recall >= 0.96`** (`choose_threshold_precision_aware`), giúp giảm FP **−72%** (`1,513 → 423`) và tăng OOD Precision gần gấp đôi (`23.45% → 46.39%`).

**Câu 6: Tại sao v4 có tới 7 phép Domain Augmentation và vì sao phải chuyển sang không gian đẳng hướng `raw52_to_aspect_kpts` trước khi xoay/phối cảnh?**
> **Trả lời:** Mở `training/augmentations.py`: nếu xoay trực tiếp trên tọa độ đã chuẩn hóa `[0, 1] × [0, 1]` của hộp chữ nhật méo `w ≠ h`, hình người sẽ bị bóp méo phi vật lý và các kênh vận tốc/`aspect`/`torso_angle` sẽ sai lệch nhau. Chuyển về không gian đẳng hướng $(X=(x_n-0.5)a,\; Y=y_n-0.5)$ rồi mới xoay roll `±18°`, phối cảnh, speed warp `0.7×–1.4×`, che khuất có cấu trúc, sau đó đóng gói ngược bằng `aspect_kpts_to_raw52` và chạy `build_features` đảm bảo tất cả 108 kênh nhất quán 100%.

**Câu 7: Tại sao khi trích xuất tập Le2i phải dùng `ffmpeg -an` qua subprocess thay vì `cv2.VideoCapture`?**
> **Trả lời:** Mở `training/extract_public_datasets.py:_iter_video_frames_safe`: nhiều file `.avi` cũ trong Le2i bị hỏng header luồng âm thanh MP3 khiến codec `mp3float` bên trong FFmpeg/OpenCV gây lỗi tràn bộ nhớ C++ (`corrupted size vs. prev_size`) đánh sập cả kernel Colab. Tách sang subprocess `ffmpeg -an` tắt hẳn audio giúp cách ly hoàn toàn lỗi này.

**Câu 8: Nhóm làm sao tránh việc video giao thông Đà Nẵng (`vn_traffic`, `y=0`) vô tình có người ngã thật làm bẩn nhãn âm?**
> **Trả lời:** Mở `training/extract_public_datasets.py:extract_multiperson_outdoor_tracks_raw52`: sau khi tách từng người bằng ByteTrack, bật `filter_collapsed_outliers=True` tự động loại bỏ bất kỳ cửa sổ nào có `≥ 2` bước nằm ngang (`torso_angle ≥ 1.10 rad & aspect ≥ 1.30` hoặc `aspect ≥ 1.65`) hoặc `max(aspect) ≥ 1.75`.

---

### Nhóm B — Kiến trúc Deep Learning & Explainability

**Câu 9: Tại sao dùng Heterogeneous Ensemble 3 kiến trúc (ST-GCN + Transformer + BiLSTM) thay vì chỉ tăng kích thước 1 kiến trúc?**
> **Trả lời:** 3 kiến trúc có *inductive bias* bổ trợ nhau (`model.py`): **BiLSTM** mạnh về quan hệ tuần tự liên tục, **ST-GCN** khai thác cấu trúc đồ thị 17 khớp xương + ma trận kề thích ứng `A_adapt`, còn **Skeleton Transformer** nắm bắt phụ thuộc xa trên toàn cửa sổ 30 bước. Thực nghiệm chứng minh (`docs/v4_results/v4_multi_arch_benchmark.json`): không kiến trúc đơn nào đạt bằng Ensemble 9 models (`PR-AUC 0.8996`, `FP = 423` so với `547–573`, OOD PR-AUC `0.5897`, OOD ADL FA `0/6` so với `1/6` của ST-GCN và Transformer đơn).

**Câu 10: `SkeletonStreamExtractor` bổ sung 68 chiều (Bone + Acceleration) thành 176 chiều có làm hỏng tính tương thích ngược 108 chiều không?**
> **Trả lời:** Hoàn toàn không! Mở `model.py:SkeletonStreamExtractor`: phép tính `bone_xy = xy - index_select(xy, parent_idx)` và `acc = vel[t] - vel[t-1]` được đặt ngay trong `forward()` bằng toán tử thuần PyTorch/ONNX opset-17. Do đó mọi file cache dữ liệu, `features.py`, pipeline suy luận và file `.onnx` vẫn nhận đúng 1 đầu vào chuẩn `(B, 30, 108)`.

**Câu 11: Tại sao `SkeletonTransformerFallNet` phải tự viết `_ExplicitMultiHeadSelfAttention` thay vì dùng `nn.MultiheadAttention` có sẵn của PyTorch?**
> **Trả lời:** Mở `model.py:_ExplicitMultiHeadSelfAttention`: `nn.MultiheadAttention` sử dụng nhân hợp nhất (fused SDPA/FlashAttention) thường sinh toán tử không tương thích hoặc lệch sai số khi xuất ONNX opset-17 và lượng tử hóa TensorRT FP16. Viết tường minh bằng `Linear → reshape → matmul → softmax → matmul` bảo đảm xuất ONNX/TensorRT đạt sai số `< 1e-4` tuyệt đối.

**Câu 12: Làm sao chứng minh định lượng với hội đồng là mô hình v4 thực sự "thông minh hơn" v2 chứ không chỉ học vẹt?**
> **Trả lời:** Mở `explainability.py` và `docs/V4_BENCHMARK_AND_DEPLOYMENT.md` mục 7: phân tích SHAP trên tập OOD chỉ ra ở **v2**, đặc trưng tĩnh `aspect_ratio + daspect` chiếm tới **`52.4%`** (đường tắt "hộp ngang = ngã" → báo giả khi nằm ngủ/cúi). Sang **v4**, nhóm tĩnh này giảm chỉ còn **`6.19%`**, còn động học thực sự **`xy_pos (48.63%) + velocity (25.00%) = 73.63%`** dẫn đầu, khớp cổ chân (`R/L-Ankle`) và thân trên là tâm điểm — khớp hoàn toàn với bản chất vật lý của cú ngã.

**Câu 13: Chế độ `--explain-hud` chạy realtime có làm chậm FPS vì phải chạy SHAP không?**
> **Trả lời:** Không! SHAP chỉ dùng cho phân tích offline (`explainability.py`). Khi chạy realtime `--explain-hud`, `model.py:compute_fast_joint_importance` dùng trực tiếp Temporal Attention `α_t` (đầu ra phụ có sẵn từ `forward_with_attention`) nhân với `|x|` và chuẩn L2 cột trọng số lớp chiếu đầu tiên — **không cần backpropagation**, chỉ tốn **`< 0.1 ms`** mỗi khung hình.

---

### Nhóm C — Anti-ADL, Tracking & Động học Tai nạn Đường phố

**Câu 14: Trình bày bộ lọc Anti-ADL 3 tầng và giải thích tại sao ngồi nhanh, cúi nhặt đồ hay chống đẩy (plank) không bị báo giả?**
> **Trả lời:** Mở `anti_adl.py:_update_track_decision`, `_has_rapid_fall_kinematics`, `_is_horizontal_posture` và `features.py:extract_frame_sample`:
> - **Tầng 1 (Động học nhanh):** Loại nằm xuống chậm, xoay ghế (cần tốc độ lõi `≥ 0.085`, hông hạ thực `≥ 0.0085`, và có xoay thân dương hoặc mở rộng aspect; khóa `had_non_horizontal_prior` chặn trở mình trên giường).
> - **Tầng 2 (Bền vững AI):** Đòi **`≥ 3` cửa sổ dương liên tiếp** trong trí nhớ xung `2.0s`.
> - **Tầng 3 (Xác minh nằm ngang sau va chạm):** Phải giữ tư thế nằm sàn **`≥ 3/6` bước**; cú ngồi/cúi bị chặn bởi khóa chân/đùi/cẳng chân thẳng đứng (`_is_horizontal_posture` Rule 0), còn chống đẩy/plank/burpee bị chặn ngay bởi cờ **`is_plank_arm_propped`** (`features.py`).

**Câu 15: Camera chạy ở 15 FPS, 30 FPS hay 60 FPS thì cửa sổ trượt 30 bước có bị chạy nhanh/chậm sai lệch so với lúc huấn luyện không?**
> **Trả lời:** Không! Mở `anti_adl.py:process_detections` (L3224–3255): nhóm thay phép đếm frame cứng bằng **bộ lấy mẫu phân số 15.0 Hz (`sample_dt_accum`)** với chu kỳ mục tiêu `target_dt = frame_stride / 30.0 = 0.0667s`. Dù camera chạy 10, 30 hay 60 FPS, dữ liệu đẩy vào `track.samples` luôn giữ đúng nhịp `15 Hz` như dữ liệu huấn luyện (và `compute_window_kinematics` cũng chuẩn hóa vận tốc theo `eff_lag = max(dt*15, 1)`).

**Câu 16: Nếu người ngã nhanh bị mờ chuyển động khiến YOLO mất dấu hoặc ByteTrack đổi ID giữa chừng thì hệ thống xử lý thế nào?**
> **Trả lời:** Mở `anti_adl.py:_try_relink_switched_track`: hệ thống có 2 đường nối lại ID — **Path A (`≤ 1.0s`)** nối lại ngay khi hộp đứng chuyển sang hộp ngang theo `scale_ratio`/`containment`/trung vị 7 khớp neo, và **Path B (`0.20s–3.50s`)** phục hồi người bị mờ chuyển động biến mất rồi xuất hiện lại ở tư thế nằm sụp trên sàn. Đồng thời có **3 khóa chống người đứng cạnh (Bystander) cướp ID** và khóa `unphysical_snap` chống nhảy góc giả.

**Câu 17: Hệ thống phát hiện rơi cống/hố ga (`PIT_FALL`) như thế nào khi nạn nhân biến mất chỉ trong chưa đầy 1 giây (cửa sổ AI chưa kịp đầy)?**
> **Trả lời:** Mở `anti_adl.py:_record_plunge_point`, `_smooth_plunge_series`, `_evaluate_vanished_tracks`: **Nhánh 2** ghi quỹ đạo `PlungePoint` ở tốc độ gốc ngay từ frame 1 (bỏ qua warmup AI). Khi người biến mất `≥ 1.20s` (`0.80s` trong vùng `hazard`), hệ thống lọc spike 1 frame, **neo hình học tại đúng đỉnh trước sụt `pit_apex_idx`** (miễn nhiễm hiện tượng đi xa camera) và kiểm tra 3 chế độ: **2A** rơi toàn thân, **2B** lún từ chân lên, và **2C `rim-clipped sink`** (bắt sụt cống khi hộp co `≥ 22%` trong khi YOLO ghim khớp chân ảo tại mép cống `bot_drift ≤ 0.16` — đã kiểm chứng trên `test5.mp4`).

**Câu 18: Làm thế nào phân biệt người đi bộ vòng qua sau xe ô tô đỗ với tai nạn lao xe đâm khuất sau xe đỗ (`OCCLUDED_FALL` Nhánh 3B)?**
> **Trả lời:** Mở `anti_adl.py:_evaluate_vanished_tracks` & `_has_far_side_reemergence`, `outdoor_guard.py:HeavySceneGuard`: Nhánh 3B yêu cầu đồng thời 5 điều kiện — (1) vật cản là **xe đứng yên** (`not is_moving`), (2) tốc độ lao về phía xe cao `≥ 1.40 H/s` và **không phanh** (`tail_speed ≥ 55%`), (3) bị che khuất tăng dần (mất chân/cắt hộp), (4) **không có người thẳng đứng xuất hiện lại ở phía bên kia xe (`_has_far_side_reemergence`)**, và (5) biến mất lâu hơn `1.4×` thời gian dự kiến để đi xuyên qua chiều dài xe. Người đi vòng qua sẽ xuất hiện bên kia xe nên bị hủy báo động vĩnh viễn.

**Câu 19: Tại sao cần thêm Nhánh 4A (`_evaluate_crash_collapse`) và tại sao bộ lọc người đi xe máy (`Rider guard`) không làm bỏ sót tai nạn xe máy?**
> **Trả lời:** Trên camera góc rộng trực diện như `test2.mp4`, nạn nhân ngã xe máy nằm co sát đất và bị che chân sau bánh xe nên `normalize_frame` độc lập từng frame khó thấy độ tụt tuyệt đối. **Nhánh 4A** giải quyết bằng 6 cổng vật lý: ghi ký ức tốc độ tiếp cận `≥ 1.40 H/s`, kiểm tra khựng động năng (`v_fwd ≤ 45%`), tư thế sụp (`h ≤ 0.58H, aspect ≥ 1.35, torso ≥ 0.90`), đầu rơi thực (`≥ 0.25H` hoặc `≥ 0.35H` khi khuất chân), duy trì `≥ 0.75s`, và xóa sạch trí nhớ nếu dừng đứng bình tĩnh `≥ 0.45s`. Quan trọng nhất, **Rider guard là non-destructive**: `anti_adl.py` luôn cập nhật `samples`, `ref_h`, `_update_approach_kinematics` *trước* khi lọc Rider, và `is_active_two_wheeler_rider()` nhả khóa ngay tức thì khi người nghiêng `≥ 0.72 rad`, sụt chiều cao `≤ 0.72H` hoặc xe dừng!

---

### Nhóm D — Tối ưu Hiệu năng, Triển khai Edge & Bảo mật 24/7

**Câu 20: Cơ chế All-in-One 2-Stage Adaptive Cascade (`--model-profile auto`) hoạt động ra sao và có làm giảm độ chính xác không?**
> **Trả lời:** Mở `edge_runtime.py:AdaptiveCascadeFallClassifier`: Stage 1 dùng **ST-GCN ONNX (`~3.15 ms`)** lọc toàn bộ khung hình sau phép biến đổi affine chính xác (`sai số 2.38e-7`). Hơn `90%` cửa sổ bình thường (`p < 0.20`) dừng ngay ở Stage 1; chỉ cửa sổ nghi ngờ (`p ≥ 0.20`) mới chuyển lên Stage 2 **Heterogeneous Ensemble 9 models (`thr = 0.5582`)**. Do ghi đè hoàn toàn kết quả bằng Stage 2 tại mọi cửa sổ vượt gate, độ chính xác đạt sai lệch **`0.00e+00`** so với chạy `accurate` 100% khung hình, và khi có `≥ 3` người cùng vượt gate trên Apple Silicon sẽ tự nạp lười **PyTorch MPS** nhanh gấp **`1.90×`**.

**Câu 21: Chế độ mặc định `--scene auto` hoạt động thế nào để vừa nhẹ trong nhà, vừa bảo vệ ngoài đường mà không tự tải file nặng?**
> **Trả lời:** Mở `main.py:__init__`, `_update_auto_scene_state`, `_maybe_upgrade_auto_hd_pose` và `outdoor_guard.py:find_local_env_weights`: khởi động nhẹ bằng `yolo11n-pose.pt @ 640`, chỉ nâng lên `yolo11m-pose.pt @ 960` (có rollback an toàn) nếu phát hiện camera `≥ 1920px` và có sẵn file cục bộ; chỉ dò file phân vùng trên đĩa (`yoloe-11l-seg → yolo11l-seg → yolo11s-seg → yolo11n-seg`, không tự tải mạng). Ở `[auto:indoor]` chỉ quét môi trường `~1.5 Hz`; thấy phương tiện/hố nguy hiểm mới nâng lên `[auto:outdoor]` quét `~5.0 Hz` và giữ `10.0s` trước khi hạ lại.

**Câu 22: Hệ thống tăng tốc gấp ~3× trên video CCTV 3.4K / 60 FPS (`test1.mp4`, `test2.mp4`) bằng cách nào mà không làm sai đồng hồ vật lý?**
> **Trả lời:** Mở `main.py:run` và `stream_loader.py:skip_frames`: với file cục bộ `≥ 1280px` và `≥ 50 FPS`, đặt `frame_step = round(fps/30) = 2` và bỏ qua frame xen kẽ bằng `cap.grab()` (không giải mã màu BGR nên rất nhanh), vẫn đếm `raw_frame_idx` đầy đủ nên `stream_clock = raw_frame_idx / stream.fps` chính xác 100%, mở `VideoWriter` theo `effective_fps`, và chỉ thu nhỏ ảnh preview `cv2.imshow` tối đa `1280px` (giữ full-res cho AI và ảnh cứu hộ).

**Câu 23: Nếu gửi ảnh qua Telegram mất 1–3 giây do mạng chậm thì video camera có bị đơ không? Nếu gửi lỗi 429/mất mạng thì sao?**
> **Trả lời:** Mở `telegram_alert.py`: hoàn toàn không đơ video vì `trigger_alert()` chỉ nén JPEG (`< 1 ms`) rồi đẩy `AlertPayload` vào `Queue` cho luồng nền `TelegramAlertWorker` xử lý HTTP POST bất đồng bộ. Với lỗi **HTTP 429** (rate limit) hệ thống đọc `Retry-After` (tối đa 5s) và thử lại; với **HTTP 5xx** chờ `0.25s` thử lại; nếu vẫn thất bại thì gọi `_rollback_cooldown()` trả lại trạng thái cooldown cũ để khung sau có thể gửi lại ngay mà không phải đợi oan 60 giây.

**Câu 24: Hệ thống có những biện pháp bảo mật và ổn định 24/7 nào khi chạy thực tế?**
> **Trả lời:** (1) Nạp `.pt` bằng `weights_only=True` kèm allowlist tối thiểu (`model.py`); (2) Che `TELEGRAM_BOT_TOKEN` trong mọi log, traceback và gắn `_BotTokenRedactingFilter` lên logger `urllib3.*` (`telegram_alert.py`); (3) Che mật khẩu & query token trong mọi URL RTSP/HTTP (`stream_loader.py`); (4) Tự xóa ảnh cũ giữ tối đa `1,000` snapshot trong `alerts/`, giới hạn kích thước mọi `deque`/tombstone ID và xử lý `clock rollback` + RTSP catch-up burst (`anti_adl.py`, `stream_loader.py`).

**Câu 25: Giới hạn hiện tại của hệ thống v4 là gì và hướng phát triển tiếp theo (v5)?**
> **Trả lời:** Trung thực nêu rõ 4 giới hạn đã đo đạc (`docs/V4_BENCHMARK_AND_DEPLOYMENT.md` mục 9): (1) Tập `le2i` (video cũ, góc rất thấp) vẫn là nguồn khó nhất (`PR-AUC 0.6559`, `FPR 6.27%`); (2) Góc quay thẳng đứng từ trần (top-down, ví dụ trẻ ngồi xe tập đi lăn cầu thang) nằm ngoài phân phối dữ liệu huấn luyện; (3) `normalize_frame` chuẩn hóa độc lập từng khung hình làm bộ phân loại neural ít nhạy với ca va chạm nằm co trên đường (hiện đã bù ở tầng động học qua Nhánh 4A; hướng v5 sẽ bổ sung trực tiếp kênh tỷ lệ chiều cao theo track `h_t / ref_h` vào đầu vào mạng); (4) Tối ưu thêm lượng tử hóa QAT/INT8 và triển khai thực tế trên NVIDIA Jetson Orin với TensorRT 10.x.
