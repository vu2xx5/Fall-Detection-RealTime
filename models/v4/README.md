# `models/v4/` — Trọng số Sản xuất Fall Detection v4 (không đẩy lên Git)

Thư mục này chứa bộ **trọng số sản xuất v4** đã tinh gọn (`80.23 MB` / `76.52 MiB`), huấn luyện trên NVIDIA RTX PRO 6000 Blackwell (9 nguồn dữ liệu, 303.760 cửa sổ).
Chỉ `README.md` này được track bằng Git; toàn bộ `*.pt`, `*.onnx`, `*.engine`, `*.trt`, `*.plan`, `*.meta.json` nằm trong `.gitignore`
và được lưu trên **Google Drive: `MyDrive/fall_detection_v4/`**.
Fallback: nếu thư mục này trống, hệ thống tự lùi về `fall_bilstm_v2.pt` ở thư mục gốc repo.

Kết quả benchmark & hình SHAP/Attention: [`docs/v4_results/`](../../docs/v4_results/) · Hướng dẫn triển khai: [`docs/V4_BENCHMARK_AND_DEPLOYMENT.md`](../../docs/V4_BENCHMARK_AND_DEPLOYMENT.md).

## 1. Danh mục file sản xuất (kích thước thật + SHA256)

*(MB = `10^6` byte; các con số MiB = `2^20` byte trong `edge_benchmark_v4.json` nhỏ hơn ~4,6%. Các trọng số trung gian `fall_improved_bilstm_v4_*` và `*_v4_ensemble.pt` đã được lược bỏ vì 3 seed ImprovedBiLSTM, ST-GCN và Transformer đều đã nhúng sẵn trong `fall_v4_hetero_ensemble`.)*

| File | Kích thước | Vai trò | SHA256 |
| :--- | ---: | :--- | :--- |
| `fall_v4_hetero_ensemble.meta.json` | 8.9 KB | Metadata Ensemble 9 model: ngưỡng 0.5582, chuẩn hóa mean/std | `4f8626d359bdacc9ae7cb98e98fcec588e069cabf02c244ded8180f68af2b166` |
| `fall_v4_hetero_ensemble.onnx` | 30.47 MB | ONNX FP32 — Ensemble 9 model (Stage 2 của auto và accurate) | `82d8b51a7fbd2a92921a4c5770b4a46574031876a57beebc54b7d808bdc5d221` |
| `fall_v4_hetero_ensemble.pt` | 30.46 MB | PyTorch FP32 — Ensemble 9 model (Auto-MPS khi batch >= 3 và backend pytorch) | `551861ae3836276683568bf496bc2f566bead524cac2fa37d18fc5ead36af628` |
| `fall_stgcn_v4_best.meta.json` | 7.4 KB | Metadata ST-GCN: ngưỡng 0.5863, chuẩn hóa mean/std | `5a8213b6243f1e7bc5838c54c498e294450df5ef54dbba1d1cdfb389d3d90ae9` |
| `fall_stgcn_v4_best.onnx` | 3.89 MB | ONNX FP32 — ST-GCN (Stage-1 fast gate >= 0.20 của auto và fast) | `d7de2af0fee0b6d9f1c36fa78cb6684005e55c35d02454dc389b4a322e7fa7ba` |
| `fall_stgcn_v4_best.pt` | 3.91 MB | PyTorch FP32 — ST-GCN (profile fast với backend pytorch) | `93099a38e3e62da6b4d03325336ea22f95328c7133d0ab3cdd0128f0dc6287ea` |
| `fall_stgcn_v4_best_int8.meta.json` | 7.4 KB | Metadata ST-GCN INT8 (dùng chung ngưỡng/chuẩn hóa với FP32) | `5a8213b6243f1e7bc5838c54c498e294450df5ef54dbba1d1cdfb389d3d90ae9` |
| `fall_stgcn_v4_best_int8.onnx` | 1.11 MB | ONNX INT8 (lượng tử hóa cho Mini-PC / thiết bị biên) | `81a75beeae075b2dc80960785dc0c4a57a887e55af7e9ea582322ead1e789da0` |
| `fall_skeleton_transformer_v4_best.meta.json` | 9.0 KB | Metadata Skeleton Transformer: ngưỡng 0.4999, chuẩn hóa mean/std | `97fee4a1be1284aa8cb93acf11015492377c1952370a54d5c4e3b2407ab397ff` |
| `fall_skeleton_transformer_v4_best.onnx` | 4.54 MB | ONNX FP32 — Skeleton Transformer (profile ultra-fast) | `2e2bbbe2e19e21bda55dffc25cc28dd6d73063dbdd46f0ea6bcc5a3705569c7d` |
| `fall_skeleton_transformer_v4_best.pt` | 4.51 MB | PyTorch FP32 — Skeleton Transformer (profile ultra-fast với backend pytorch) | `fe07d5422e4e25e2e159e6b6a00743670fd2b0d50898a2df636c38f4cbcc663a` |
| `fall_skeleton_transformer_v4_best_int8.meta.json` | 9.0 KB | Metadata Skeleton Transformer INT8 (dùng chung ngưỡng/chuẩn hóa với FP32) | `97fee4a1be1284aa8cb93acf11015492377c1952370a54d5c4e3b2407ab397ff` |
| `fall_skeleton_transformer_v4_best_int8.onnx` | 1.31 MB | ONNX INT8 (lượng tử hóa siêu nhẹ) | `a988bae4d7ceacc64431c0171845f6f3577a4c877375b1ac37f26a9ac7116ebc` |

Tổng cộng **13 file sản xuất** (`8` file trọng số `.onnx`/`.pt` + `5` sidecar `.meta.json` = `80.23 MB`, + `README.md`). Kiểm tra checksum sau khi tải:

```bash
cd models/v4 && shasum -a 256 -c <(grep -E '^\| `' README.md | awk -F'`' 'length($4)==64 {print $4"  "$2}')
```

> Các file `*_int8.meta.json` trùng nội dung (cùng SHA256) với bản FP32 tương ứng để `OnnxFallClassifier` nạp trực tiếp `*_int8.onnx` qua `--checkpoint`.

## 2. Ngưỡng đã hiệu chuẩn (đọc trực tiếp từ `.meta.json`)

`thr` áp dụng lên xác suất **sau hiệu chỉnh nhiệt độ** (`temperature`). Chỉ số ở tập test hợp nhất (9 nguồn); `ADL FA` = tỉ lệ video ADL báo giả.
`seq/stride/dim` = `seq_len`/`frame_stride`/`feature_dim` (khớp xương huấn luyện trích bằng `yolo11s-pose.pt`).

| Meta | Kiến trúc | `threshold` | `temperature` | PR-AUC | Precision | Recall | F1 | Event Recall | ADL FA | seq/stride/dim | `--model-profile` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `fall_v4_hetero_ensemble.meta.json` | HETEROGENEOUS_ENSEMBLE (9) | `0.5582` | `1.0000` | 0.8996 | 85.93% | 82.90% | 84.39% | 94.44% | 1.46% | 30/2/108 | `auto` (Stage 2) · `accurate` |
| `fall_stgcn_v4_best.meta.json` | ST-GCN | `0.5863` | `0.4298` | 0.8633 | 77.88% | 82.35% | 80.06% | 92.87% | 2.68% | 30/2/108 | `auto` (Stage 1 gate `0.20`) · `fast` |
| `fall_skeleton_transformer_v4_best.meta.json` | Skeleton Transformer | `0.4999` | `0.3718` | 0.8493 | 75.70% | 80.75% | 78.14% | 92.87% | 3.90% | 30/2/108 | `ultra-fast` |

## 3. Ánh xạ `--model-profile` (mặc định: All-in-One `auto`)

| Profile | Luồng checkpoint ưu tiên → fallback | Kiến trúc | Dùng khi |
| :--- | :--- | :--- | :--- |
| `auto` *(mặc định, alias `all-in-one`)* | Stage 1 `fall_stgcn_v4_best.onnx` (`gate >= 0.20`) → Stage 2 `fall_v4_hetero_ensemble.onnx` (+ lazy `.pt` MPS khi batch `≥ 3`) → `fall_bilstm_v2.pt` | **2-Stage Adaptive Cascade + Auto-MPS** | **Khuyến nghị cho mọi kịch bản**: nhẹ `~3.15 ms` ở trạng thái bình thường, giữ nguyên độ chính xác Ensemble 9 model (`thr = 0.5582`) khi nghi ngờ ngã |
| `accurate` | `fall_v4_hetero_ensemble.onnx` → `.pt` → `fall_bilstm_v2.pt` | Ensemble 9 model (luôn chạy) | Chạy cố định 9 model trên mọi cửa sổ; `0/192` FP giao thông VN, `0/6` video ADL OOD báo giả |
| `fast` | `fall_stgcn_v4_best.onnx` → `.pt` → `fall_bilstm_v2.pt` | ST-GCN đơn | Cân bằng tốc độ/độ chính xác trên Mini-PC (INT8: `fall_stgcn_v4_best_int8.onnx`) |
| `ultra-fast` | `fall_skeleton_transformer_v4_best.onnx` → `.pt` → `fall_bilstm_v2.pt` | Skeleton Transformer đơn | CPU rất yếu / nhiều luồng camera |
| `legacy-v2` | `fall_bilstm_v2.pt` (thư mục gốc) | ImprovedBiLSTM v2 | Tương thích ngược / so sánh v2 vs v4 |

`--checkpoint <path>` luôn ưu tiên hơn `--model-profile`. Khi chạy mặc định, hệ thống kết hợp `--model-profile auto` và `--scene auto`:

```bash
# Mặc định All-in-One (2-Stage Cascade + Auto-MPS + Adaptive Scene Guard)
python3 main.py --source 0 --explain-hud

# Ghi đè tường minh profile hoặc scene khi cần
python3 main.py --source 0 --model-profile accurate --scene indoor
python3 main.py --source video.mp4 --model-profile fast --scene outdoor --roi-config configs/hanoi_street_roi.example.json
```

## 4. Độ trễ suy luận (chỉ phần classifier, không gồm YOLO pose)

### Mac Apple Silicon (đo trên máy dev)

| Mô hình / Chế độ | Backend | Batch = 1 | Batch = 4 |
| :--- | :--- | ---: | ---: |
| **All-in-One `auto` (trạng thái tĩnh / đi lại, `p < 0.20`)** | `cascade-onnx` (Stage 1 ST-GCN) | **3.16 ms** | ~11.3 ms |
| **All-in-One `auto` (khi `≥ 3` người cùng vượt gate `≥ 0.20`)** | `cascade-onnx+mps` (Stage 1 + Auto-MPS Stage 2) | — | **33.67 ms** *(1.90× nhanh hơn CPU ONNX 63.90 ms)* |
| `fall_v4_hetero_ensemble.onnx` (`accurate`) | ONNX CPU | 14.31 ms | 41.28 ms |
| `fall_v4_hetero_ensemble.pt` (`accurate`) | PyTorch MPS | 18.63 ms | 22.05 ms |
| `fall_stgcn_v4_best.onnx` (`fast`) | ONNX CPU | 3.15 ms | 11.30 ms |
| `fall_stgcn_v4_best_int8.onnx` | ONNX CPU INT8 | 2.97 ms | 10.03 ms |
| `fall_skeleton_transformer_v4_best.onnx` (`ultra-fast`) | ONNX CPU | 0.50 ms | 1.56 ms |

Gợi ý: để mặc định `--model-profile auto` hệ thống đã tự dùng ONNX CPU (`~3.16 ms`) cho cảnh thường và tự bật PyTorch MPS khi có từ `3` người trở lên cần xác minh ở Stage 2.

### NVIDIA RTX PRO 6000 Blackwell (CUDA) — `fall_v4_hetero_ensemble`, nguồn: [`edge_benchmark_v4.json`](../../docs/v4_results/edge_benchmark_v4.json)

| Backend | Batch = 1 | Batch = 4 | Batch = 8 | Windows/s (B=8) |
| :--- | ---: | ---: | ---: | ---: |
| ONNX Runtime FP32 (CUDA) | 5.91 ms | 6.94 ms | 7.41 ms | 1079.5 |
| PyTorch FP32 (CUDA) | 7.49 ms | 7.72 ms | 7.73 ms | 1035.5 |
| PyTorch FP32 (CPU, máy huấn luyện) | 20.94 ms | 35.62 ms | 49.65 ms | 161.1 |

Sai lệch tối đa ONNX vs PyTorch FP32: `2.07e-4` (< `1e-3`); sai lệch Stage 2 của `auto` so với `fall_v4_hetero_ensemble.onnx` độc lập: `0.00e+00` (CPU ONNX) và `1.19e-7` (Auto-MPS).

## 5. Khôi phục đúng bộ 13 file sản xuất từ Google Drive

1. Mở `MyDrive/fall_detection_v4/` (thư mục Colab đã xuất sau khi huấn luyện).
2. Tải 13 file trong bảng mục 1 vào `models/v4/` (tối thiểu để bật đủ 2-Stage Cascade + Auto-MPS của `auto`: `fall_stgcn_v4_best.{onnx,meta.json}` và `fall_v4_hetero_ensemble.{onnx,pt,meta.json}`).
3. Đồng bộ tự động đúng 13 file sản xuất bằng Google Drive for Desktop (bỏ qua các file trung gian không dùng lúc suy luận):
   ```bash
   rsync -av \
     --include='fall_v4_hetero_ensemble.onnx' \
     --include='fall_v4_hetero_ensemble.pt' \
     --include='fall_v4_hetero_ensemble.meta.json' \
     --include='fall_stgcn_v4_best.onnx' \
     --include='fall_stgcn_v4_best.pt' \
     --include='fall_stgcn_v4_best.meta.json' \
     --include='fall_stgcn_v4_best_int8.onnx' \
     --include='fall_stgcn_v4_best_int8.meta.json' \
     --include='fall_skeleton_transformer_v4_best.onnx' \
     --include='fall_skeleton_transformer_v4_best.pt' \
     --include='fall_skeleton_transformer_v4_best.meta.json' \
     --include='fall_skeleton_transformer_v4_best_int8.onnx' \
     --include='fall_skeleton_transformer_v4_best_int8.meta.json' \
     --exclude='*' \
     "$HOME/Google Drive/My Drive/fall_detection_v4/" models/v4/
   ```
   *(Hoặc dùng `gdown --folder "<LINK_THU_MUC_DRIVE_fall_detection_v4>" -O models/v4` rồi xóa `fall_improved_bilstm_v4_*` và `*_v4_ensemble.pt` nếu tải cả thư mục huấn luyện.)*
4. Kiểm tra SHA256 (mục 1 — phải báo `OK` toàn bộ `13/13` file), rồi chạy `python3 main.py --source 0 --explain-hud`; log khởi động sẽ xác nhận `profile=auto (all-in-one) | stgcn(gate>=0.20) -> fall_v4_hetero_ensemble.onnx (9 members, thr=0.5582, backend=cascade-onnx, ...)`.
5. Các cache huấn luyện Colab (`*_pose.npz`, `seed_cache/`) được lưu riêng trên Google Drive và không cần tải về máy khi chạy suy luận.

Xuất lại ONNX/INT8/TensorRT (`--no-fp16` cho FP32): `python3 export_edge.py --help` · Đo độ trễ theo profile: `python3 benchmark_edge.py --model-profile auto --iters 200`.
