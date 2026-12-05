# Kịch Bản Thuyết Trình, Giải Thích Chi Tiết Notebook Huấn Luyện & Kiến Trúc Hệ Thống Thời Gian Thực

- **Đề tài:** Hệ thống Phát hiện Té ngã và Cảnh báo Thời gian thực *(Real-Time Multi-Person Fall Detection & Telegram Alert)*
- **Học phần:** Chuyên đề Tốt nghiệp Khoa học Dữ liệu (KHDL) — Báo cáo Giữa kỳ (Mốc 3)
- **GVHD:** Thầy Lê Xuân Hiền
- **Nhóm thực hiện:** Trần Quang Vũ · Trần Quang Minh · Nguyễn Minh Quân
- **File huấn luyện tham chiếu:** `fall_detection_v2_train_clean.ipynb` *(16 cell: 7 Markdown + 9 Code, chạy thực tế trên Google Colab GPU Tesla T4)*
- **File trọng số triển khai:** `fall_bilstm_v2.pt` *(1,74 MB · 432.034 tham số · 30 tensor · 12 trường metadata)*
- **Slide Canva (12 trang):** https://www.canva.com/d/sKyzjnsvR-nI7yq
- **Thời lượng thuyết trình mục tiêu:** **10–12 phút** (**12 slide** — chia đều **4 slide / thành viên**, trung bình ~55–60 giây/slide)

> **Mục lục nhanh:**
> - [PHẦN 1: KỊCH BẢN THUYẾT TRÌNH 12 SLIDE (~10–12 PHÚT)](#phần-1-kịch-bản-thuyết-trình-12-slide-1012-phút)
> - [PHẦN 2: GIẢI THÍCH CHI TIẾT & DỄ HIỂU FILE `fall_detection_v2_train_clean.ipynb`](#phần-2-giải-thích-chi-tiết--dễ-hiểu-file-fall_detection_v2_train_cleanipynb)
> - [PHẦN 3: CÁCH XÂY DỰNG HỆ THỐNG THỜI GIAN THỰC TỪ `fall_bilstm_v2.pt`](#phần-3-cách-xây-dựng-hệ-thống-thời-gian-thực-từ-fall_bilstm_v2pt)
> - [PHẦN 4: CHỨC NĂNG VÀ NHIỆM VỤ CỦA TỪNG FILE & TỪNG THƯ MỤC](#phần-4-chức-năng-và-nhiệm-vụ-của-từng-file--từng-thư-mục)
> - [PHẦN 5: BỘ CÂU HỎI PHẢN BIỆN THƯỜNG GẶP (HUẤN LUYỆN & HỆ THỐNG)](#phần-5-bộ-câu-hỏi-phản-biện-thường-gặp-huấn-luyện--hệ-thống)

---
---

# PHẦN 1: KỊCH BẢN THUYẾT TRÌNH 12 SLIDE (~10–12 PHÚT)

> **Phân công đều cho nhóm 3 người (mỗi người đúng 4 slide):**
> - **Thành viên 1 (Slide 1 – 4, ~3,5 phút):** Mở đầu, bài toán thực tế, kiến trúc End-to-End & dữ liệu đa nguồn chống rò rỉ.
> - **Thành viên 2 (Slide 5 – 8, ~4 phút):** 108 đặc trưng & `ImprovedBiLSTM`, kết quả Test nội bộ, đường cong huấn luyện 19 Epoch + ma trận nhầm lẫn/che khuất & kiểm thử ngoài miền OOD.
> - **Thành viên 3 (Slide 9 – 12, ~4 phút):** Bộ lọc Anti-ADL 3 tầng + {{TEST_COUNT}} test tự động & kiểm chứng video thực tế, triển khai hệ thống từ `fall_bilstm_v2.pt` (HUD & Telegram), đề xuất kỹ thuật & kế hoạch Tuần 10–14.
> - Nói chậm, rõ chữ, nhìn thầy cô/khán giả; **không đọc nguyên văn slide** mà chỉ vào con số nổi bật rồi diễn giải ngắn gọn.

---

### Slide 1 — Trang bìa (~30 giây)
**Lời thuyết trình:**
> "Em xin chào thầy và các bạn. Em đại diện nhóm gồm Trần Quang Vũ, Trần Quang Minh và Nguyễn Minh Quân, dưới sự hướng dẫn của thầy Lê Xuân Hiền, xin trình bày báo cáo giữa kỳ đề tài: **Hệ thống Phát hiện Té ngã và Cảnh báo Thời gian thực**.
> Hệ thống của nhóm kết hợp **YOLOv11-Pose** (tự ưu tiên bản `yolo11s-pose.pt`, tự lùi về `yolo11n-pose.pt`) để trích khung xương đa người, mô hình chuỗi thời gian nhẹ **ImprovedBiLSTM**, bộ lọc động học **Anti-ADL** chống báo động giả và gửi ảnh cảnh báo tức thời qua **Telegram**."

---

### Slide 2 — Bài toán & Thách thức Thực tế (~50 giây)
**Lời thuyết trình:**
> "Mục tiêu của nhóm là biến camera phổ thông — như webcam hoặc camera IP RTSP — thành hệ thống giám sát té ngã 24/7 cho nhiều người cùng lúc và báo ngay về điện thoại qua Telegram.
>
> Khi đưa mô hình từ phòng lab ra vận hành thực tế, nhóm đối mặt với **4 thách thức lớn**:
> 1. Hệ thống phải chạy thời gian thực, độ trễ thấp trên cả GPU lẫn CPU/Apple Silicon.
> 2. Dữ liệu mất cân bằng rất mạnh: tỷ lệ Fall / No_Fall rất thấp, khoảng **1 : 15** (chính xác `1 : 14,75`).
> 3. Rất dễ **báo động giả** trước các hoạt động sinh hoạt hàng ngày (ADL) như ngồi xuống nhanh, cúi nhặt đồ, quỳ gối, ngả ghế hay nằm xuống giường từ từ.
> 4. Khi người bị che khuất một phần cơ thể hoặc đổi góc quay, ánh sáng ngoài phòng lab (*Domain Shift / OOD*), độ chính xác thường sụt giảm mạnh."

*Chuyển ý:* *"Để giải quyết đồng thời 4 thách thức này, nhóm xây dựng kiến trúc khép kín ở trang tiếp theo."*

---

### Slide 3 — Kiến trúc Hệ thống End-to-End (~55 giây)
**Lời thuyết trình:**
> "Đây là luồng xử lý thực tế gồm **5 bước** đang chạy trong mã nguồn của nhóm:
> - **Bước 1 — Luồng Video (`stream_loader.py`):** Đọc Webcam hoặc camera RTSP ở độ trễ thấp, tự kết nối lại khi rớt mạng và ẩn mật khẩu URL.
> - **Bước 2 — Pose & Tracking (`main.py` + `bytetrack_fall.yaml`):** Dùng **YOLOv11-Pose** (tự ưu tiên `yolo11s-pose.pt`, fallback `yolo11n-pose.pt`, `det_conf = 0,15`) lấy 17 khớp xương COCO cho từng người và gắn ID bằng **ByteTrack tùy chỉnh (`new_track_thresh = 0,18`, `track_buffer = 45`)**, bổ sung **tự nối lại ID trong 1,0 giây**, **chống cướp ID người đứng cạnh** và **phục hồi ngã mờ chuyển động trong 3,5 giây**.
> - **Bước 3 — Trích xuất Chuỗi (`features.py`):** Gom **30 bước** với `stride = 2` (khởi động nhanh sau `8` bước `≈ 0,5 giây`, đầy cửa sổ ~2 giây ở 30 FPS) và biến đổi thành **108 đặc trưng động học**.
> - **Bước 4 — Phân loại Sâu (`model.py`):** Đưa qua **ImprovedBiLSTM** với ngưỡng **`0,4581`** tối ưu theo F2-score.
> - **Bước 5 — Anti-ADL & Cảnh báo (`anti_adl.py` + `telegram_alert.py`):** Lọc động học triệt tiêu báo giả rồi gửi ảnh chụp trực tiếp về Telegram với thời gian nghỉ **60 giây/người**."

---

### Slide 4 — Dữ liệu Đa nguồn & Chia tách Chống Rò rỉ (~1 phút)
**Lời thuyết trình:**
> "Trong notebook huấn luyện bản sạch **`fall_detection_v2_train_clean.ipynb`**, nhóm gộp **3 bộ dữ liệu** bổ trợ nhau với tổng cộng **298.140 cửa sổ** (`18.927` Fall, `279.213` No_Fall) và **7.098 nhóm video độc lập**:
> - **SAFER-Activities** chiếm **96,42%** (`287.474` cửa sổ từ 467 chuỗi Normal và 142 chuỗi Xe lăn, gom thành `79` nhóm cảnh đa góc máy, `mean_vis = 0,963`).
> - **Kaggle Fall-Video** chiếm **2,33%** (`6.959` cửa sổ hợp lệ từ 6.988 CSV), cân bằng tốt giữa Fall (`3.127`) và No_Fall (`3.832`).
> - **OCCU** chiếm **1,24%** (`3.707` cửa sổ, `60` nhóm), che khuất mạnh bởi đồ đạc (`mean_vis = 0,713`).
>
> Điểm cốt lõi là chiến lược **StratifiedGroupKFold 5-fold (`seed 42`)** phân tầng kép theo Nguồn × Nhãn và gom mọi góc máy của cùng cảnh quay vào chung 1 group. Nhờ vậy tập Test gồm **69.169 cửa sổ** (`4.262` Fall) thuộc **1.417 video độc lập**, tuyệt đối không rò rỉ dữ liệu."

*Chuyển ý:* *"Tiếp theo, mời bạn [Tên thành viên 2] trình bày chi tiết đặc trưng, mô hình và kết quả đánh giá."*

---

### Slide 5 — Đặc trưng 108 Chiều & Kiến trúc ImprovedBiLSTM (~1 phút)
**Lời thuyết trình:**
> "Ở mỗi khung hình, từ 17 khớp xương, nhóm chuẩn hóa theo khung bao khít của chính người đó (`52` chiều thô) rồi mở rộng thành **108 đặc trưng động học** bất biến vị trí và khoảng cách camera:
> - **34 chiều** tọa độ `(x, y)` chuẩn hóa, **34 chiều** `Confidence & Mask ≥ 0,20`, **34 chiều** vận tốc dịch chuyển từng khớp, và **6 chiều** tổng hợp gồm `Aspect`, góc nghiêng thân `torso_angle`, đạo hàm `dangle`, `daspect`, tỷ lệ khớp nhìn thấy `visible` và `mean_conf`.
>
> Kiến trúc **ImprovedBiLSTM** gồm 4 khối: lớp chiếu `Linear + LayerNorm + GELU` (`108 → 96`), **BiLSTM 2 tầng** (`hidden = 96`, đầu ra `192` chiều, `dropout = 0,35`), **Dual Pooling** gộp Additive Tanh Attention và Temporal Max-Pooling (`384` chiều), cuối cùng là **Classifier Head** (`384 → 96 → 1`). Toàn mạng chỉ có **432 nghìn tham số (`1,74 MB`)**, rất nhẹ cho thời gian thực. Khi huấn luyện, nhóm dùng Augmentation lật trái–phải + giả lập che khuất, `pos_weight = √(neg/pos)` và tối ưu ngưỡng theo **F2-score**."

---

### Slide 6 — Kết quả Đánh giá trên Tập Test Nội bộ (~55 giây)
**Lời thuyết trình:**
> "Trên toàn bộ **69.169 cửa sổ** thuộc 1.417 video độc lập của tập Test nội bộ, mô hình đạt kết quả đồng đều và khớp chặt với Validation:
> - **Event Recall đạt 97,70%** — gần như không bỏ sót sự kiện ngã thật nào ở cấp độ video.
> - **ROC-AUC đạt 0,9838**, **PR-AUC đạt 0,8875**, và **F1-Score đạt 78,56%** (`Recall 87,66%`, `Precision 71,18%`).
>
> Tách riêng 3 nguồn dữ liệu ở bảng và biểu đồ bên dưới: **Kaggle** đạt cao nhất (`F1 91,44%`, `PR-AUC 98,14%`); **OCCU** dù che khuất mạnh vẫn đạt **100% Event Recall** và `ROC-AUC 0,9957`; còn **SAFER** đạt **100% Event Recall** nhưng Precision là `68,88%` do video sinh hoạt kéo dài."

---

### Slide 7 — Huấn luyện 19 Epoch & Phân tích Lỗi Nội bộ (~1 phút)
**Lời thuyết trình:**
> "Nhìn vào đường cong huấn luyện thực tế 19 epoch trên GPU **Tesla T4** bên trái: `Train Loss` giảm đều từ `0,2975` xuống `0,0836`, còn `Validation PR-AUC` tăng nhanh và đạt đỉnh **`0,8922` tại Best Epoch 11**. Từ Epoch 12 đến 15 không phá kỷ lục nên bộ lịch `ReduceLROnPlateau` tự giảm tốc độ học một nửa ở mốc Epoch 15→16 (thấy rõ loss tụt sâu từ `0,1107` xuống `0,0944`), sau đó Early Stopping dừng ở Epoch 19 và nạp lại trọng số tốt nhất tại Epoch 11 với ngưỡng F2 **`0,4581`**.
>
> Ở bên phải, ma trận nhầm lẫn trên 69.169 cửa sổ cho thấy **Accuracy 97,05%** và **FPR cấp cửa sổ chỉ 2,33%** (`1.513` FP trên `64.907` mẫu không ngã; `3.736` TP và `526` FN). Đặc biệt ở khối dưới, khi khớp bị che khuất nặng (`vis < 0,35`, `n = 781`), **Recall vẫn đạt 90,91%** và mức che khuất vừa đạt **91,38%** — chứng minh kỹ thuật Augmentation xóa 1–5 khớp nửa sau cửa sổ phát huy hiệu quả rõ rệt."

---

### Slide 8 — Kiểm thử Ngoài Miền (SAFER Non-Lab OOD) (~55 giây)
**Lời thuyết trình:**
> "Để kiểm tra khả năng tổng quát hóa ngoài thực tế, nhóm đánh giá mô hình trên **30 video SAFER Non-Lab (OOD)** quay hoàn toàn ngoài phòng lab và không tham gia huấn luyện.
>
> Kết quả chỉ ra một phát hiện rất đáng giá: mô hình vẫn bắt trúng **100% sự kiện ngã thật** (`Event Recall = 100%`, `ROC-AUC = 0,9008`, `Recall cửa sổ = 76,61%`), nhưng **Precision sụt mạnh từ 68,88% xuống 23,45%** (giảm **45,43 điểm phần trăm**, kéo `PR-AUC` còn `0,4594` và `F1` còn `35,90%`).
> Có **3 nguyên nhân chính**: Domain Shift khi đổi góc máy và ánh sáng ngoài lab, lệch tỷ lệ nguồn (SAFER chiếm 96,42%) và tích lũy báo giả trên chuỗi hoạt động ADL dài. Do đó, nhóm thiết kế tầng hậu xử lý **Anti-ADL** và hệ thống triển khai ở các trang sau — mời bạn [Tên thành viên 3] trình bày tiếp."

---

### Slide 9 — Bộ lọc Động học Anti-ADL & Kiểm thử Tự động (~1 phút)
**Lời thuyết trình:**
> "Để chặn báo giả ADL trước khi gửi Telegram, nhóm xây dựng **bộ lọc động học Anti-ADL 3 tầng** trong `anti_adl.py` và `features.py`:
> - **Tầng 1 — Động học nhanh:** Yêu cầu vận tốc khớp lõi **`≥ 0,085`**, hông có di chuyển thực sự **`≥ 0,015`** (chặn ngả ghế hay cúi bàn làm việc), kết hợp tốc độ xoay thân chiều dương **`dangle > 0`** (bỏ qua chiều đứng dậy) hoặc mở rộng khung bao `daspect`.
> - **Tầng 2 — Bền vững thời gian:** Cần tối thiểu **3 cửa sổ liên tiếp** vượt ngưỡng và tư thế **nằm ngang sau va chạm (`≥ 3/6 bước`)**, loại ngay cú ngồi nhanh hay cúi nhặt đồ.
> - **Tầng 3 — Chống nhiễu, Đứt ID & Mờ chuyển động:** Lọc nhiễu khung lỗi (`< 4` khớp hoặc `conf < 0,20`) nhưng vẫn hỗ trợ tốt **ngã nửa thân** khi chân bị khuất, tự nối lại ID ByteTrack trong **1,0 giây** kèm **chống cướp ID người đứng cạnh**, và **phục hồi ca ngã mờ chuyển động trong 3,5 giây** (`blur_fall_relink_seconds = 3,5s`).
>
> Ở phía dưới là 3 trạng thái render thực tế từ `visualizer.py`: `NORMAL`, `ADL FILTERED` (chặn cú cúi chậm dù BiLSTM đoán `p = 0,61`) và `FALL DETECTED`. Nhóm đã xây dựng và vượt qua **{{TEST_COUNT}}/{{TEST_COUNT}} test `pytest`** cùng **5/5 `verify_pipeline.py`**: bắt đúng 100% ngã toàn thân, nửa thân, xe lăn và **0 báo giả** trên các bẫy ADL khó; trên video thực tế `test2.mp4` hệ thống xác nhận đúng ca ngã của `Person #1` lúc ~11,87s (`conf = 0,995`, 0 báo giả) ở **~42 FPS trên Apple MPS**, đồng thời ghi nhận giới hạn OOD với tình huống trẻ ngồi xe tập đi lăn cầu thang góc nhìn từ trần (`test3.mp4`)."

---

### Slide 10 — Triển khai Hệ thống Thực tế từ `fall_bilstm_v2.pt` (~1 phút)
**Lời thuyết trình:**
> "Từ file trọng số huấn luyện trên Colab, nhóm đóng gói **`fall_bilstm_v2.pt` (1,74 MB)** thành một gói triển khai tự mô tả gồm **12 metadata**: ngoài `state_dict` (`30` tensor, `432.034` tham số), file chứa sẵn `mean/std` 108 chiều, `threshold = 0,4581`, `seq_len = 30`, `frame_stride = 2` và chuỗi hợp đồng `feature_schema`. Nhờ đó khi chạy thực tế, đầu vào khớp **bit-for-bit (`max_abs_diff = 0,0`)** với lúc huấn luyện.
>
> Hệ thống phần mềm được tổ chức sạch thành **8 module Python** xoay quanh `main.py` kèm cấu hình tracker **`bytetrack_fall.yaml`** — tự làm nóng (pre-warmup) mô hình lúc khởi động, chỉ cần `8` bước đệm (`WARMUP x/8`, `~0,5s`) là bắt đầu suy luận, chạy mượt ~42 FPS trên Apple Silicon (`mps`), CUDA và CPU. Ở góc phải là giao diện HUD render thực tế từ `visualizer.py` với **6 trạng thái rõ ràng**, nhãn tự kẹp sát mép phải không bị cắt chữ, và mẫu tin nhắn **Telegram bất đồng bộ**: ảnh nén JPEG mất dưới 1 ms rồi đẩy sang hàng đợi nền gửi HTTP, giữ **cooldown 60 giây riêng từng người** và tự lưu ảnh dự phòng vào `alerts/` nên không bao giờ làm giật video."

---

### Slide 11 — Đề xuất Kỹ thuật Học sâu Nâng cao (~50 giây)
**Lời thuyết trình:**
> "Để giải quyết triệt để bài toán OOD ở giai đoạn **Tuần 10 đến 14**, nhóm đề xuất **4 nâng cấp kỹ thuật trọng tâm**:
> 1. **ST-GCN / Skeleton Transformer:** Khai thác trực tiếp đồ thị liên kết giải phẫu 17 khớp xương thay vì chuỗi phẳng BiLSTM.
> 2. **Focal Loss + Hard Negative Mining:** Tập trung phạt nặng các mẫu ADL khó để giảm trực tiếp 1.513 FP và cân bằng tỷ trọng SAFER–OCCU–Kaggle.
> 3. **Domain Generalization & Multi-Seed:** Bổ sung tăng cường góc quay, tốc độ khung hình và chạy đa seed, đặt mục tiêu đưa **Precision OOD lên trên 50%**.
> 4. **Diễn giải & Tăng tốc Biên:** Trực quan hóa **Attention / SHAP** để phân tích khớp gây lỗi và xuất suy luận sang **ONNX / TensorRT**."

---

### Slide 12 — Kế hoạch Tuần 10–14 & Q&A (~45 giây)
**Lời thuyết trình:**
> "Về lộ trình 5 tuần còn lại:
> - **Tuần 10–11:** Bổ sung Baseline ML truyền thống, chạy đa seed và huấn luyện thử nghiệm ST-GCN / Transformer trên cùng bộ chia.
> - **Tuần 12:** Tối ưu Focal Loss, Hard Negative Mining, Domain Augmentation và đo định lượng Anti-ADL trên toàn bộ 30 video OOD.
> - **Tuần 13:** Triển khai diễn giải Attention / SHAP, tinh chỉnh Anti-ADL thực tế và tối ưu suy luận ONNX.
> - **Tuần 14:** Đánh giá tổng thể, hoàn thiện demo thực tế và báo cáo cuối kỳ. Toàn bộ mã nguồn và {{TEST_COUNT}} bài test đã được nhóm công khai tại **`github.com/vu2xx5/Fall-Detection-RealTime`**.
>
> Phần trình bày của nhóm em đến đây là kết thúc. Em cảm ơn thầy và các bạn đã lắng nghe, rất mong nhận được câu hỏi và góp ý từ thầy cô ạ!"
---
---

# PHẦN 2: GIẢI THÍCH CHI TIẾT & DỄ HIỂU FILE `fall_detection_v2_train_clean.ipynb`

Phần này bám sát **100% mã nguồn và output thực tế** trong file mới **`fall_detection_v2_train_clean.ipynb`** (bản đã dọn sạch và huấn luyện lại trên Google Colab GPU **Tesla T4**).

## 2.1. Bản đồ toàn bộ 16 Cell trong Notebook mới

Notebook mới được cấu trúc lại thành **6 mục lớn**, gồm **16 cell** (**7 cell Markdown** tiêu đề + **9 cell Code** thực thi):

| Cell | Loại | Mục / Nhiệm vụ chính | Đầu ra thực tế khi chạy trên Colab |
| :---: | :---: | :--- | :--- |
| **Cell 0** | Markdown | Giới thiệu tổng quan 6 giai đoạn của notebook huấn luyện bản sạch | *(Văn bản mô tả)* |
| **Cell 1** | Markdown | `## 1. Thiết lập môi trường, Import & Cấu hình` | *(Tiêu đề)* |
| **Cell 2** | **Code** | Cài `kaggle scikit-learn pandas tqdm`; import thư viện; khai báo hằng số `SEED=42`, `SEQ_LEN=30`, `FRAME_STRIDE=2`, `RAW_DIM=52`, `FEATURE_DIM=108`, `CHUNK_SIZE=10000`, `FEATURE_SCHEMA`, `CFG`; gọi `seed_everything(42)` và chọn GPU | `Device: cuda \| GPU: Tesla T4` |
| **Cell 3** | **Code** | Mount Google Drive (`/content/drive`); bật cờ 3 nguồn (`USE_KAGGLE`, `USE_SAFER`, `USE_OCCU`, `AUTO_DOWNLOAD = True`); khai báo đường dẫn dataset, thư mục lưu và 2 file cache `.npz` (`safer_pose.npz`, `occu_pose.npz`) | `Drive already mounted at /content/drive` |
| **Cell 4** | Markdown | `## 2. Chuẩn bị bộ dữ liệu Kaggle & Kiểm tra Cache OCCU` | *(Tiêu đề)* |
| **Cell 5** | **Code** | Kiểm tra và tự tải bộ Kaggle `payutch/fall-video-dataset` (nếu chưa có); kiểm tra file cache `occu_pose.npz` trên Drive | `[Kaggle] Đã có sẵn 6988 file CSV tại /content/datasets/fall_video, bỏ qua bước tải.` · `[OCCU] Dùng cache có sẵn.` |
| **Cell 6** | Markdown | `## 3. Tiền xử lý khung xương (52 chiều) & Kỹ thuật Đặc trưng (108 chiều)` | *(Tiêu đề)* |
| **Cell 7** | **Code** | Khai báo `CLASSES`, `LEFT_RIGHT`, `FALL_LABEL_IDS=[9, 10]`, `MIN_FALL_FRAMES=5` và 7 hàm tiền xử lý: `normalize_frame`, `read_kpts_csv`, `pad_or_sample`, `load_csv_raw`, `_pad_seq_and_labels`, `safer_pkl_to_windows`, `build_features` | *(Định nghĩa hàm)* |
| **Cell 8** | Markdown | `## 4. Đọc & Gộp 3 Bộ dữ liệu bằng Disk Memory-Map (Chống tràn RAM Colab)` | *(Tiêu đề)* |
| **Cell 9** | **Code** | Định nghĩa `save_features_memmap`; đọc Kaggle (3.848 No_Fall + 3.140 Fall CSV), đọc SAFER (`467` normal + `142` wheelchair annotation → lưu `safer_pose.npz`), nạp cache OCCU (`occu_pose.npz`); sinh đặc trưng 108 chiều theo lô 10.000 mẫu và ghép thành 1 file memmap `X_all.npy` trên đĩa | `X_all: (298140, 30, 108) \| Total Fall: 18927 \| Total No_Fall: 279213 \| Groups: 7098` |
| **Cell 10** | Markdown | `## 5. Dataset, Kiến trúc ImprovedBiLSTM, Metrics & Huấn luyện` | *(Tiêu đề)* |
| **Cell 11** | **Code** | Định nghĩa **1 lớp duy nhất `FallDataset`** (hỗ trợ đọc thẳng memmap theo `indices` + 3 phép Augmentation khi `train=True`), kiến trúc `ImprovedBiLSTM`, hàm `predict_proba`, `choose_threshold` (`beta=2`), `metrics`, `format_metrics`, và `compute_mean_std_chunked` | *(Định nghĩa lớp & hàm)* |
| **Cell 12** | **Code** | Chia Outer `StratifiedGroupKFold(5)` (`Train+Val / Test`); định nghĩa `fit_model(tr_idx, va_idx)`; chia Inner `StratifiedGroupKFold(5)` (`Train / Val`); huấn luyện mô hình với Early Stopping + `ReduceLROnPlateau` + lưu `checkpoint_best.pt` lên Drive; chọn ngưỡng F2 trên Val | `Train+Val: 228971 \| Test: 69169 \| Test Fall: 4262 \| Test videos: 1417` · **`Best epoch: 11/19`** · `val_PR_AUC = 0.8922` · `threshold = 0.4581` |
| **Cell 13** | Markdown | `## 6. Đánh giá Chi tiết (Test Nội bộ · 3 Nguồn · Che khuất · OOD) & Lưu Artifact` | *(Tiêu đề)* |
| **Cell 14** | **Code** | Đánh giá `TEST OVERALL`, `classification_report`, `confusion_matrix`, đánh giá riêng từng nguồn (`kaggle`, `occu`, `safer`), đánh giá theo 3 mức che khuất (`<0.35`, `0.35-0.65`, `>=0.65`) và đánh giá OOD trên `SAFER Non-Lab Test Set` (30 video) | Toàn bộ kết quả bảng 2.8 bên dưới |
| **Cell 15** | **Code** | Đóng gói dict `artifact` (12 khóa), lưu `fall_bilstm_v2.pt` & `test_metrics.json` vào cả `/content/fall_detection_v2` và `/content/drive/MyDrive/fall_detection_v2`, rồi tự động tải `fall_bilstm_v2.pt` về máy (`files.download`) | `Saved model: /content/fall_detection_v2/fall_bilstm_v2.pt` · `Backed up to Drive: /content/drive/MyDrive/fall_detection_v2` |

> **So với bản cũ, notebook `fall_detection_v2_train_clean.ipynb` gọn và sạch hơn ở đâu?**
> 1. Gộp hai lớp `FallDataset` và `IndexedFallDataset` trùng lặp thành **1 lớp `FallDataset` duy nhất** có tham số `indices=None`.
> 2. Đổi tên hàm `predict` thành `predict_proba` cho đúng ngữ nghĩa (trả về xác suất sau Sigmoid).
> 3. Gom cấu hình và kiểm tra sớm dữ liệu Kaggle/OCCU lên đầu, bỏ code thử nghiệm dư thừa, và tự động tải file `fall_bilstm_v2.pt` về máy sau khi huấn luyện xong (`AUTO_DOWNLOAD = True`).
> 4. Cho ra **kết quả định lượng chính xác tuyệt đối** khớp 100% với `fall_bilstm_v2.pt` đang triển khai.

---

## 2.2. Giải thích các hằng số đầu Cell 2 (và `FEATURE_SCHEMA` là gì?)

Ở Cell 2, notebook khai báo các hằng số cốt lõi:
- `SEED = 42`: Cố định bộ sinh số ngẫu nhiên của Python, NumPy và PyTorch (cả CPU và CUDA) để mỗi lần chạy lại ra kết quả nhất quán.
- `SEQ_LEN = 30`, `FRAME_STRIDE = 2`: Cứ 2 khung hình gốc lấy 1 khung (`[::2]`), gom đủ 30 bước thành 1 mẫu đầu vào. Với video 30 FPS, 1 cửa sổ dài `30 × 2 / 30 = 2 giây`.
- `RAW_DIM = 52`, `FEATURE_DIM = 108`: Mỗi khung hình sau chuẩn hóa có 52 số thô, sau đó được biến đổi thành 108 đặc trưng động học.
- `CHUNK_SIZE = 10000`: Xử lý dữ liệu theo từng lô 10.000 cửa sổ để không bị tràn RAM Colab.
- `FEATURE_SCHEMA = "xy34+confidence17+mask17+aspect+velocity34+visible+mean_conf+angle+dangle+daspect"`:
  - **Đây không phải là công thức tự sinh dữ liệu**, mà là một **chuỗi mô tả ("nhãn dán" / hợp đồng cấu trúc dữ liệu)** do lập trình viên đặt tên để ghi nhớ chính xác thứ tự nối 10 nhóm kênh trong hàm `build_features` (`34 + 17 + 17 + 1 + 34 + 1 + 1 + 1 + 1 + 1 = 108`).
  - Chuỗi này được lưu thẳng vào file `fall_bilstm_v2.pt` ở Cell 15. Khi hệ thống thực tế chạy (`model.py`), nó tự kiểm tra `checkpoint["feature_schema"] == EXPECTED_FEATURE_SCHEMA` — nếu sau này có ai sửa thứ tự đặc trưng lúc train mà quên sửa `features.py`, hệ thống sẽ lập tức cảnh báo thay vì dự đoán sai âm thầm!

---

## 2.3. Dữ liệu đầu vào gồm 3 nguồn nào?

Thay vì dùng ảnh RGB (nặng, dễ nhiễu bởi ánh sáng, nền phòng và màu quần áo), toàn bộ dữ liệu đầu vào là **chuỗi tọa độ 17 khớp xương 2D chuẩn COCO** theo thời gian, mỗi khớp gồm 3 số `(x, y, confidence)`:

> **17 khớp chuẩn COCO (chỉ số `0 → 16`):**
> `0`: mũi · `1–2`: mắt trái/phải · `3–4`: tai trái/phải · `5–6`: vai trái/phải · `7–8`: khuỷu tay trái/phải · `9–10`: cổ tay trái/phải · `11–12`: hông trái/phải · `13–14`: đầu gối trái/phải · `15–16`: cổ chân trái/phải.

Chi tiết 3 nguồn dữ liệu đã đọc thực tế ở Cell 9:

| Nguồn dữ liệu | Định dạng gốc | Số cửa sổ (Windows) | Tỷ trọng | Fall (`1`) | No_Fall (`0`) | Số nhóm video độc lập | Độ rõ khớp TB (`mean_vis`) | Vai trò trong tập huấn luyện |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SAFER-Activities** | 2 file `.pkl` NTU: `aic_normal` (`467` chuỗi) + `aic_wheelchair` (`142` chuỗi) | **287.474** | **96,42%** | 15.401 | 272.073 | **79** | `0,963` | Đa góc camera, cả người đi bộ & xe lăn, chuỗi hoạt động dài |
| **Kaggle Fall-Video** | `6.988` file `.csv` (`3.848` No_Fall + `3.140` Fall; bỏ `29` file rỗng/toàn 0) | **6.959** | **2,33%** | 3.127 | 3.832 | **6.959** | `0,945` | Clip ngắn, tỷ lệ nhãn cân bằng giúp học ranh giới rõ |
| **OCCU** | File cache `occu_pose.npz` (trích sẵn bằng `yolo11n-pose.pt`) | **3.707** | **1,24%** | 399 | 3.308 | **60** | `0,713` | Bị đồ đạc che khuất nặng → tăng độ bền che khuất |
| **TỔNG CỘNG** | **Gộp thành `X_all.npy` trên ổ cứng** | **298.140** | **100%\*** | **18.927** *(6,35%)* | **279.213** *(93,65%)* | **7.098** | — | **Mất cân bằng `1 : 14,75`** |

*\*Tổng 96,42% + 2,33% + 1,24% = 99,99% do làm tròn 2 chữ số thập phân. Ngoài ra còn 1 file riêng `aic_normal_test_set_with_split_3d.pkl` (**30 video** quay ngoài phòng lab) không đưa vào Train/Val mà giữ riêng để đánh giá OOD ở Cell 14.*

---

## 2.4. Cách xử lý dữ liệu từ tọa độ thô → 52 chiều → 108 đặc trưng (Cell 7)

### Bước A — Chuẩn hóa 1 khung hình: `normalize_frame(kpts)` (`17×3 → 52` chiều)
Hãy tưởng tượng 2 người cùng ngã, một người đứng gần camera (cao 400 pixel), một người đứng xa góc phòng (cao 100 pixel). Nếu đưa thẳng tọa độ pixel vào mạng nơ-ron, mạng sẽ bị rối bởi vị trí và độ lớn. `normalize_frame` giải quyết việc này bằng 4 bước:
1. **Lọc khớp tin cậy:** Giữ các khớp có `conf >= 0.20` và `x > 0, y > 0`. Nếu khung hình có **ít hơn 2 khớp hợp lệ** → trả về vector toàn `0` (khung rỗng/lỗi).
2. **Đóng khung bao khít (tight bounding box):** Tìm `xmin, xmax, ymin, ymax` bao quanh các khớp hợp lệ → tính chiều rộng $w = \max(x_{\max} - x_{\min}, 10^{-5})$ và chiều cao $h = \max(y_{\max} - y_{\min}, 10^{-5})$.
3. **Co tọa độ về hình vuông chuẩn `[0, 1] × [0, 1]`:**
   $$x_{\text{norm}} = \text{clip}\!\left(\frac{x - x_{\min}}{w}, 0, 1\right), \quad y_{\text{norm}} = \text{clip}\!\left(\frac{y - y_{\min}}{h}, 0, 1\right)$$
   Khớp không hợp lệ bị gán `(0, 0, 0)`. Nhờ đó dữ liệu **bất biến với vị trí đứng** và **bất biến với khoảng cách camera**.
4. **Thêm chiều thứ 52 — Tỷ lệ khung bao (`aspect`):** $\text{aspect} = \text{clip}(w / h,\; 0,\; 5)$.
   - Người đứng thẳng: rộng nhỏ hơn cao → `aspect ≈ 0,3 – 0,5`.
   - Người ngã nằm ngang: rộng lớn hơn cao → `aspect > 1,0`.
   - Tổng hợp: `17 khớp × (x_norm, y_norm, conf) = 51` chiều + `1` chiều `aspect` = **`52` chiều (`RAW_DIM = 52`)**.

### Bước B — Cắt cửa sổ thời gian (`SEQ_LEN = 30`, `FRAME_STRIDE = 2`)
- **Với Kaggle (`load_csv_raw` + `pad_or_sample`):** Mỗi file CSV là 1 clip ngắn → lấy bước nhảy `[::2]` → chuẩn hóa từng khung. Nếu clip ít hơn 30 bước thì lặp lại khung cuối cho đủ 30; nếu dài hơn 30 bước thì chọn đều đúng 30 khung bằng `np.linspace`.
- **Với SAFER (`safer_pkl_to_windows`):**
  1. Nếu khung có nhiều người (`kp.ndim == 4`), chọn người có điểm tin cậy trung bình cao nhất (`nanargmax`).
  2. Lấy bước nhảy `[::2]`, nếu video ngắn hơn 30 bước thì lặp khung cuối (`_pad_seq_and_labels`).
  3. **Gom nhóm chống rò rỉ đa góc máy:** Dùng regex xóa hậu tố góc camera (`_d\d+`, `_Camera_\d+`, `_cam\d+`) trên tên `frame_dir` để mọi góc máy của cùng một cảnh đều có chung `base_group = "safer:<stem>"`.
  4. **Trượt cửa sổ chồng lấn 50%:** Cửa sổ dài `30`, bước nhảy `step = 15`. Bỏ qua các cửa sổ toàn 0 (đoạn video bị làm đen).
  5. **Lọc nhãn mơ hồ ở rìa cú ngã (`MIN_FALL_FRAMES = 5`):** Trong SAFER, nhãn `9` (*unstable*) và `10` (*fall*) là trạng thái ngã (`FALL_LABEL_IDS = [9, 10]`):
     - `n_fall == 0` → gán nhãn **`0` (No_Fall)**.
     - `n_fall >= 5` → gán nhãn **`1` (Fall)**.
     - `1 <= n_fall <= 4` (cửa sổ chỉ mới chạm rìa đầu/cuối cú ngã) → **bỏ qua** để nhãn huấn luyện sắc nét, không gây nhiễu cho mô hình.

### Bước C — Kỹ thuật Đặc trưng 108 chiều: `build_features(raw)` (`(N, 30, 52) → (N, 30, 108)`)

| Vị trí kênh | Số chiều | Tên trong `FEATURE_SCHEMA` | Công thức tính & Ý nghĩa dễ hiểu |
| :---: | :---: | :--- | :--- |
| `[0 : 34]` | **34** | `xy34` | Tọa độ `(x, y)` đã chuẩn hóa của 17 khớp → biết hình dáng cơ thể ở từng thời điểm. |
| `[34 : 51]` | **17** | `confidence17` | Độ tin cậy YOLO Pose của 17 khớp (`0` nếu bị che/nhiễu). |
| `[51 : 68]` | **17** | `mask17` | Mặt nạ nhị phân `1` nếu `conf >= 0.20`, ngược lại `0` → báo trực tiếp cho mạng biết khớp nào đang có mặt, khớp nào bị khuất. |
| `[68 : 69]` | **1** | `aspect` | Tỷ lệ `w / h` của khung bao người → phân biệt tư thế dọc và ngang. |
| `[69 : 103]` | **34** | `velocity34` | `np.diff(xy, axis=1, prepend=xy[:, :1])` — vận tốc dịch chuyển từng khớp giữa bước `t` và `t-1` (bước đầu = 0) → phân biệt ngã nhanh với nằm chậm. |
| `[103 : 104]` | **1** | `visible` | Tỷ lệ số khớp nhìn thấy trong khung (`mean(mask)` ∈ `[0, 1]`). |
| `[104 : 105]` | **1** | `mean_conf` | Độ tin cậy trung bình trên các khớp nhìn thấy được. |
| `[105 : 106]` | **1** | `angle` | **Góc nghiêng thân người (`torso_angle`, radian):** Tính từ trung điểm vai `(5, 6)` và trung điểm hông `(11, 12)`: $dx = (x_{\text{vai}} - x_{\text{hông}}) \cdot \text{aspect}$, $dy = y_{\text{hông}} - y_{\text{vai}}$, $\theta = \arctan2(|dx|, dy) \cdot \text{ok}$. Đứng thẳng $\theta \approx 0$, nằm ngang $\theta \approx \pi/2 \approx 1,57$. Nhân thêm `aspect` để khôi phục đúng tỷ lệ trục ngang/dọc trước khi lấy $\arctan2$; nếu thiếu 1 trong 4 khớp vai/hông (`ok = 0`) thì gán `0`. |
| `[106 : 107]` | **1** | `dangle` | Tốc độ thay đổi góc nghiêng thân `diff(torso_angle)` → bật vọt khi đổ người đột ngột. |
| `[107 : 108]` | **1** | `daspect` | Tốc độ thay đổi tỷ lệ khung bao `diff(aspect)` → tăng nhanh khi khung bao đổ từ dọc sang ngang. |

---

## 2.5. Kỹ thuật chống tràn RAM bằng Disk Memory-Map (Cell 9 & Cell 11)

Toàn bộ mảng đặc trưng `X_all` có kích thước:
$$298.140 \times 30 \times 108 \times 4\text{ byte (float32)} \approx 3,86\text{ GB}$$
Nếu giữ nguyên trong RAM và copy khi nối 3 nguồn hoặc tách Train/Val/Test, Google Colab bản miễn phí (12,7 GB RAM) sẽ bị sập (*OOM crash*). Notebook xử lý triệt để bằng 4 cơ chế:
1. **`save_features_memmap`:** Xử lý từng nguồn theo từng lô `CHUNK_SIZE = 10.000` mẫu, ghi thẳng xuống ổ đĩa tạm `/content/temp_chunks/` (`kaggle_x.npy`, `safer_x.npy`, `occu_x.npy`), xử lý xong nguồn nào `del` + `gc.collect()` giải phóng RAM ngay nguồn đó.
2. **Ghép trực tiếp trên đĩa thành `X_all.npy`:** Đọc từng chunk 10.000 mẫu từ 3 file tạm chép sang `X_all.npy`, chép xong xóa luôn file tạm.
3. **Mở đọc dạng `mmap_mode="r"`:** Hệ điều hành chỉ nạp vào RAM đúng những chỉ số (`indices`) thuộc batch hiện tại (`batch = 64`) khi `FallDataset.__getitem__` gọi tới — gần như không tốn RAM cố định!
4. **`compute_mean_std_chunked`:** Tính `mean` và `std` chuẩn hóa trên tập `tr_idx` bằng công thức cộng dồn tổng bậc 1 (`s1`) và tổng bình phương (`s2`) theo từng lô 10.000 mẫu thay vì nạp cả tập Train vào RAM.

---

## 2.6. Chia dữ liệu chống rò rỉ & Tăng cường dữ liệu (Cell 11 & Cell 12)

### Chia tách 2 cấp bằng `StratifiedGroupKFold`
- **Nhãn phân tầng kép:** `strat_target = source_ids * 2 + y_all` (6 tổ hợp = 3 nguồn × 2 nhãn) đảm bảo cả Train, Val và Test đều giữ nguyên tỷ lệ của từng nguồn và từng lớp.
- **Outer Split (`n_splits = 5`, `SEED = 42`):** Tách **80% `Train+Val` (`228.971` cửa sổ)** và **20% `Test` (`69.169` cửa sổ, `4.262` Fall, `1.417` video)**. Toàn bộ cửa sổ thuộc cùng 1 video/cảnh đa góc máy tuyệt đối chỉ nằm ở 1 phía.
- **Inner Split (`n_splits = 5`, `SEED = 42`):** Chia tiếp `Train+Val` theo `groups` thành `tr` (Train) và `va` (Validation).
- **Chuẩn hóa Z-score không rò rỉ:** `mean` và `std = sqrt(var) + 1e-5` được tính **duy nhất trên `tr`**, rồi dùng chuẩn hóa `(x - mean) / std` cho cả Train, Val, Test và lưu cứng vào `fall_bilstm_v2.pt`.

### 3 phép Augmentation on-the-fly trong `FallDataset` (chỉ bật khi `train=True`)
1. **Lật trái–phải đồng bộ (`p = 0,5`):** Đảo tọa độ $x \leftarrow 1 - x$ trên các khớp hợp lệ (`mask > 0`), hoán đổi các cặp khớp đối xứng trái–phải (`LEFT_RIGHT`) cho cả `xy`, `conf`, `mask`, `velocity`, và đảo dấu vận tốc ngang $v_x \leftarrow -v_x$. *(6 kênh tổng hợp `aspect`, `visible`, `mean_conf`, `angle`, `dangle`, `daspect` vốn bất biến khi lật ngang nên giữ nguyên!)*
2. **Giả lập che khuất động (`p = 0,5`):** Chọn ngẫu nhiên mốc `t0` ở nửa sau cửa sổ (`15 → 26`) và `1–5` khớp ngẫu nhiên, xóa trắng toàn bộ `xy`, `velocity`, `conf`, `mask` của các khớp đó từ `t0` đến hết cửa sổ và tính lại kênh `visible` (idx 103). Giúp mô hình chịu che khuất tốt khi người ngã khuất sau bàn/ghế.
3. **Nhiễu Gaussian nhẹ:** Cộng $\mathcal{N}(0,\; 0.003)$ lên toàn cửa sổ để chống rung lắc tọa độ của YOLO Pose ngoài thực tế.

---

## 2.7. Kiến trúc mạng `ImprovedBiLSTM` & Quá trình Huấn luyện thực tế (Cell 11 & Cell 12)

### Kiến trúc mạng (`432.034` tham số · `30` tensor · `1,74 MB`)
```text
Input (Batch, 30, 108)
  │
  ▼ [1. Input Projection — self.proj]
Linear(108 → 96) → LayerNorm(96) → GELU → Dropout(0.35)
  │  shape: (Batch, 30, 96)
  ▼ [2. Temporal Encoder — self.lstm]
2-Layer Bidirectional LSTM (hidden=96, bidirectional=True, dropout=0.35)
  │  shape: (Batch, 30, 192)    ← 96 chiều đọc xuôi + 96 chiều đọc ngược
  ▼ [3. Dual Pooling — self.attn & MaxPool]
  ├── Nhánh A (Additive Tanh Attention): Linear(192→64) → Tanh → Linear(64→1) → Softmax → ∑(w·h)  ⇒ (Batch, 192)
  └── Nhánh B (Temporal Max-Pooling):    h.max(dim=1).values                                       ⇒ (Batch, 192)
  │  Ghép 2 nhánh → shape: (Batch, 384)
  ▼ [4. Classifier Head — self.head]
Linear(384 → 96) → LayerNorm(96) → GELU → Dropout(0.35) → Linear(96 → 1)
  │
  ▼
Logit (Batch,)  ──►  Sigmoid  ──►  Xác suất té ngã p ∈ [0, 1]
```

- **Tại sao kết hợp Attention + Max-Pooling?**
  - **Attention** học cách tự dồn trọng số vào đúng các bước thời gian xảy ra mất thăng bằng và va chạm.
  - **Max-Pooling** giữ lại các tín hiệu đỉnh cực đại (vận tốc rơi/góc xoay mạnh nhất) để không bị làm loãng khi lấy trung bình trên cả 30 bước.

### Cấu hình tối ưu & Diễn biến 19 Epoch thực tế từ Cell 12
- **Hàm mất mát:** `BCEWithLogitsLoss(pos_weight = sqrt(neg / pos))`. Vì tỷ lệ `neg / pos ≈ 14,75`, lấy căn bậc hai (`≈ 3,84`) giúp ưu tiên bắt cú ngã mà không làm sập Precision.
- **Bộ tối ưu & Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-3)`, `clip_grad_norm_(1.0)`, `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` theo dõi `val_PR_AUC`, Early Stopping `patience=8` (tối đa `60` epoch). Mỗi khi `val_PR_AUC` vượt kỷ lục `> 1e-5`, tự động sao lưu `checkpoint_best.pt` lên Google Drive.
- **Log thực tế từng epoch:**
  - Epoch 01 → 06: `loss` giảm đều `0,2975 → 0,1591`, `val_PR_AUC` tăng `0,7895 → 0,8605`.
  - Epoch 07: `loss = 0,1510`, `val_PR_AUC = 0,8858`.
  - **Epoch 11 (Best Epoch):** `loss = 0,1239`, **`val_PR_AUC = 0,8922`** *(mốc cao nhất, được giữ lại làm trọng số cuối)*.
  - Epoch 12 → 15: `val_PR_AUC` dao động `0,8891 → 0,8847` (4 epoch không phá kỷ lục → `ReduceLROnPlateau(patience=3)` giảm tốc độ học còn một nửa `5e-4`).
  - Epoch 16 → 19: `loss` giảm mạnh xuống `0,0944 → 0,0836` nhưng `val_PR_AUC` chỉ quanh `0,8864 → 0,8817` (dấu hiệu bắt đầu overfit tập Train) → đủ `8` epoch không cải thiện, **Early Stopping dừng tại Epoch 19** và nạp lại trọng số tốt nhất ở **Epoch 11**.
- **Chọn ngưỡng quyết định (`choose_threshold`, `beta = 2`):** Quét toàn bộ ngưỡng trên đường cong Precision–Recall của tập Validation để tối đa hóa **F2-score** (coi trọng Recall gấp 4 lần Precision) → thu được **`threshold = 0,4581`** (`0.45811399817466736`).

---

## 2.8. Toàn bộ Kết quả Đánh giá Thực tế (Cell 12 & Cell 14)

### A. Validation · Test Nội bộ · Tách 3 Nguồn · SAFER OOD
| Tập đánh giá | PR-AUC | ROC-AUC | Recall | Precision | F1-Score | Event Recall | ADL Video FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (`thr = 0,4581`) | 0,8922 | 0,9832 | 86,17% | 74,96% | 80,17% | 97,88% | 12,46% |
| **Test Tổng thể** (`69.169` cửa sổ) | **0,8875** | **0,9838** | **87,66%** | **71,18%** | **78,56%** | **97,70%** | **13,73%** |
| ↳ **Kaggle** (Test) | 0,9814 | 0,9846 | 97,62% | 85,99% | 91,44% | 97,62% | 13,16% |
| ↳ **OCCU** (Test — che khuất) | 0,9610 | 0,9957 | 95,06% | 67,54% | 78,97% | 100,0% | `NaN` *(không có video thuần ADL)* |
| ↳ **SAFER** (Test — trong lab) | 0,8637 | 0,9818 | 85,73% | 68,88% | 76,38% | 100,0% | 100,0% *(video dài, chưa qua Anti-ADL)* |
| **SAFER Non-Lab (OOD)** (`30` video ngoài lab) | **0,4594** | **0,9008** | **76,61%** | **23,45%** | **35,90%** | **100,0%** | 100,0% *(chưa qua Anti-ADL)* |

### B. Báo cáo phân lớp & Ma trận nhầm lẫn trên Test Tổng thể (`69.169` cửa sổ)
- **No_Fall (`64.907` mẫu):** Precision `0,9918` · Recall `0,9767` · F1 `0,9842`
- **Fall (`4.262` mẫu):** Precision `0,7118` · Recall `0,8766` · F1 `0,7856`
- **Accuracy tổng thể:** **`97,05%`** · Macro Avg F1: `0,8849` · Weighted Avg F1: `0,9719`
- **Ma trận nhầm lẫn:**
  - **TN (Đúng Không ngã):** `63.394` · **FP (Báo giả):** `1.513` → **FPR cấp cửa sổ** $= 1.513 / 64.907 = \mathbf{2,33\%}$
  - **FN (Bỏ sót Ngã):** `526` · **TP (Đúng Ngã):** `3.736`

### C. Độ bền theo mức độ nhìn thấy khớp (Proxy che khuất trên Test)
- **Thấp (`vis < 0,35`):** `n = 781` → **Recall = `90,91%`**
- **Trung bình (`0,35 – 0,65`):** `n = 1.191` → **Recall = `91,38%`**
- **Cao (`>= 0,65`):** `n = 67.197` → **Recall = `87,59%`**

---
---

# PHẦN 3: CÁCH XÂY DỰNG HỆ THỐNG THỜI GIAN THỰC TỪ `fall_bilstm_v2.pt`

Một câu hỏi rất quan trọng khi bảo vệ đồ án là: **"Từ file `fall_bilstm_v2.pt` huấn luyện xong trên Colab, nhóm đã xây dựng thành một phần mềm chạy camera thời gian thực như thế nào?"**

## 3.1. Bên trong file `fall_bilstm_v2.pt` thực chất chứa những gì?

Khác với cách lưu chỉ có trọng số (`torch.save(model.state_dict())`) dễ gây sai lệch khi triển khai, Cell 15 của notebook đã đóng gói **`fall_bilstm_v2.pt` (`1,74 MB`)** thành một **gói triển khai tự mô tả** gồm đúng **12 trường**:

| STT | Khóa (Key) trong `.pt` | Giá trị thực tế trong `fall_bilstm_v2.pt` | Tác dụng khi chạy hệ thống thật |
| :-: | :--- | :--- | :--- |
| 1 | `state_dict` | `30` tensor (`432.034` tham số `float32`) | Nạp trọng số chính xác (`strict=True`) vào mạng `ImprovedBiLSTM` trong `model.py`. |
| 2 | `mean` | Mảng `float32` shape `(108,)` (min `-0,0001`, max `0,9758`) | Trung bình tập Train dùng để chuẩn hóa `(x - mean) / std` khớp 100% lúc train. |
| 3 | `std` | Mảng `float32` shape `(108,)` (min `0,0394`, max `0,5469`) | Độ lệch chuẩn tập Train (`model.py` bảo vệ thêm `max(std, 1e-6)` chống chia 0). |
| 4 | `threshold` | `0.45811399817466736` (`0,4581`) | Ngưỡng quyết định tối ưu theo F2-score, tự động nạp vào bộ theo dõi. |
| 5 | `seq_len` | `30` | Độ dài hàng đợi trượt (`deque(maxlen=30)`) của từng người. |
| 6 | `frame_stride` | `2` | Nhịp lấy mẫu khung hình hợp lệ (`1` mẫu mỗi `2` khung). |
| 7 | `raw_dim` | `52` | Kiểm tra số chiều thô của `normalize_frame`. |
| 8 | `feature_dim` | `108` | Khởi tạo `in_dim = 108` cho lớp chiếu đầu tiên của `ImprovedBiLSTM`. |
| 9 | `pose_model` | `"yolo11n-pose.pt"` | Tên trọng số YOLO Pose tương thích dùng làm fallback cuối nếu không có cả `yolo11s-pose.pt` lẫn `yolo11n-pose.pt` cục bộ. |
| 10 | `feature_schema` | `"xy34+confidence17+mask17+aspect+velocity34+visible+mean_conf+angle+dangle+daspect"` | Hợp đồng kiểm tra đối chiếu với `EXPECTED_FEATURE_SCHEMA` trong `model.py`. |
| 11 | `cfg` | `{'epochs': 60, 'patience': 8, 'batch': 64, 'lr': 0.001, 'wd': 0.001, 'hidden': 96, 'dropout': 0.35}` | Đọc `hidden=96`, `dropout=0.35` để dựng lại kiến trúc mạng y hệt bản train. |
| 12 | `test_metrics` | Dict 8 chỉ số đánh giá Test tổng thể (`pr_auc: 0.8875`, `roc_auc: 0.9838`, …) | Lưu vết chất lượng phiên bản mô hình ngay trong file checkpoint. |

> **Lợi ích lớn nhất:** Sau này nếu nhóm train lại mô hình v3 (đổi `hidden`, đổi `threshold` hay `mean/std` mới), chỉ cần thay đúng file `.pt` mới là toàn bộ hệ thống tự đọc lại cấu hình mà **không cần sửa tay mã nguồn Python**!

---

## 3.2. Luồng vận hành End-to-End 7 bước của hệ thống khi chạy `python3 main.py`

```mermaid
flowchart LR
    S1["1. VideoStreamReader (stream_loader.py) · Webcam / RTSP / MP4"] --> S2["2. YOLOv11-Pose (s/n) + bytetrack_fall.yaml (main.py) · 17 khớp COCO + Track ID"]
    S2 --> S3["3. Relink ID (1s / Blur 3,5s) & Lọc nhiễu (anti_adl.py + features.py)"]
    S3 --> S4["4. Cửa sổ 30×52 (warmup=8) → 108 chiều (features.py) · Khớp bit-for-bit Colab"]
    S4 --> S5["5. ImprovedBiLSTM Batch (model.py + fall_bilstm_v2.pt) · Z-score + Sigmoid"]
    S5 --> S6["6. Bộ lọc Anti-ADL 3 tầng (anti_adl.py) · Động học + 3 win + Nằm 3/6"]
    S6 --> S7["7. Visualizer HUD & Telegram (visualizer.py + telegram_alert.py) · Cooldown 60s"]
```

### Bước 1 — Khởi tạo hệ thống (`config.py` + `model.py` + `main.py`)
1. `config.py` tự động đọc file `.env` cục bộ (nếu có) bằng hàm `_load_dotenv()` thuần chuẩn Python để nạp `TELEGRAM_BOT_TOKEN` và `TELEGRAM_CHAT_ID` mà không lộ khóa bí mật trong code Git.
2. `FallDetectionEngine.__init__` gọi `resolve_device("auto")` tự ưu tiên phần cứng theo thứ tự **`cuda` → `mps` (Apple Silicon) → `cpu`**.
3. `FallBiLSTMClassifier` mở `fall_bilstm_v2.pt`, đọc `cfg` (`hidden=96`, `dropout=0.35`), `feature_dim=108`, kiểm tra khớp `feature_schema`, dựng lại `ImprovedBiLSTM`, nạp trọng số `strict=True` và chuyển sang chế độ suy luận `model.eval()` kết hợp `@torch.inference_mode()`.
4. Nạp trọng số **YOLOv11-Pose** theo cơ chế ưu tiên tự động (`config.py` tự chọn **`yolo11s-pose.pt`** nếu có cục bộ, tự lùi về **`yolo11n-pose.pt`** nếu không có; hoặc dùng đường dẫn chỉ định qua `--yolo-weights`), khởi tạo `MultiPersonFallTracker` và `TelegramAlertService`.
5. Gọi **`_pre_warmup_models()`** chạy trước một lượt nháp nhẹ trên YOLO (`predict`, không làm nhiễu trạng thái tracker) và `ImprovedBiLSTM` để biên dịch sẵn kernel/shader GPU/MPS trước khung hình đầu tiên, loại bỏ độ khựng ~1 giây lúc khởi chạy.

### Bước 2 — Đọc luồng hình ảnh ổn định (`stream_loader.py`)
- Với **file video cục bộ** (`.mp4`) hoặc **Webcam (`0`)**: đọc tuần tự từng khung hình để không bỏ sót khung nào khi test file; riêng file video dùng đồng hồ thời gian theo FPS của video (`frames_processed / fps`) nên chạy nhanh hay chậm trên máy yếu đều giữ đúng bộ đếm giây động học!
- Với **camera mạng RTSP/RTMP/HTTP**: bật `OPENCV_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp|stimeout;5000000"`, chạy luồng nền `RTSPFrameGrabber` liên tục lấy **khung hình mới nhất** (chống trễ buffer OpenCV), tự động kết nối lại tối đa `30` lần (mỗi `2,0s`) khi mất mạng, và che mật khẩu thành `rtsp://***@host/...` trong mọi log và giao diện.

### Bước 3 — Trích khớp xương & Theo dõi đa người (`main.py` + `bytetrack_fall.yaml`)
- Mỗi khung hình đi qua `self.pose_model.track(source=frame, persist=True, tracker=bytetrack_fall.yaml, conf=0.15, iou=0.50, imgsz=640)` (có thể tùy chỉnh nhanh qua các cờ CLI `--yolo-weights`, `--imgsz`, `--det-conf`, `--tracker`, `--warmup-steps`).
- **Tối ưu `det_conf = 0.15` & `bytetrack_fall.yaml`:** Hạ ngưỡng phát hiện đầu vào xuống `0,15` giúp mở khóa tầng khôi phục điểm thấp giai đoạn 2 của ByteTrack khi người đang ngã nằm ngang hoặc bị mờ; đồng thời cấu hình riêng `bytetrack_fall.yaml` (`track_high_thresh = 0.18`, `track_low_thresh = 0.08`, `new_track_thresh = 0.18`, `track_buffer = 45`, `match_thresh = 0.8`) giữ track bền hơn cho người ở xa, góc cao hoặc bị che khuất thoáng qua mà không hạ thấp các chốt lọc Anti-ADL.
- Thu về đồng thời cho $M$ người trong khung hình: `track_ids` `(M,)`, `bboxes_xyxy` `(M, 4)` và `keypoints` `(M, 17, 3)`.

### Bước 4 — Nối lại ID nhảy, Bảo vệ người đứng cạnh & Phục hồi ngã mờ chuyển động (`anti_adl.py` + `features.py`)
- **Nối lại ID ByteTrack 2 nhánh (`_try_relink_switched_track`):**
  - **Bảo vệ chống cướp ID người đứng cạnh (Bystander Guard):** Nếu một track cũ đang trong trạng thái khởi phát ngã (`last_prob >= 0,4581` có chiều cao chuẩn), đang `VERIFYING`, hoặc đã `FALL DETECTED`, hệ thống **cấm tuyệt đối** gán nhầm cho một người đứng thẳng (`new_aspect < 0,60`) đi ngang qua gần đó (`scale_ratio < 0,75` hoặc `center_dist > 0,25`, hoặc mới mất `< 0,50s`).
  - **Nhánh A — Nối ID tức thời (`id_switch_relink_seconds = 1,0 giây`):** Khi người đang đứng đổ ngã sang ngang làm IoU tụt và ByteTrack cấp ID mới, hệ thống so khớp tỷ lệ kích thước (`scale_ratio`), độ chồng phủ (`containment`), và khoảng cách trung vị của các khớp neo (`[0, 5, 6, 11, 12, 15, 16]`) để **kế thừa liền mạch lịch sử 30 khung hình**.
  - **Nhánh B — Phục hồi ngã mờ chuyển động (`blur_fall_relink_seconds = 3,5 giây`):** Khi một người vừa có dấu hiệu khởi phát ngã (`had_fall_onset`) rồi mất dấu do mờ chuyển động (motion blur) hoặc che khuất thoáng qua, sau đó xuất hiện lại ở tư thế nằm ngang/sụp chiều cao (`new_h <= 0,65 × old_ref_scale`, `new_aspect >= 0,85`) tại vùng sàn bên dưới, hệ thống nối lại đúng ID cũ và chuyển sang `VERIFYING` (vẫn phải qua đủ chốt nằm ngang 3/6 bước mới xác nhận ngã).
- **Lọc khung nhiễu (`extract_frame_sample`):** Một khung hình chỉ hợp lệ khi có tối thiểu **`4` khớp hợp lệ** (`conf >= 0,20`, `x > 0`, `y > 0`) và độ tin cậy trung bình trên các khớp hợp lệ **`mean_conf_valid >= 0,20`**.
  - *Điểm tinh tế quan trọng:* Hệ thống đánh giá độ tin cậy trên `mean_conf_valid` thay vì trung bình toàn bộ 17 khớp — nhờ đó người **ngã nửa thân** hoặc **chân bị khuất sau bàn/ngoài mép webcam** (chỉ thấy 6–8 khớp thân trên rõ nét) **vẫn được giữ lại và phát hiện bình thường**, không bị loại oan là `OCCLUDED`!

### Bước 5 — Cửa sổ trượt từng người & Suy luận BiLSTM theo Batch (`anti_adl.py` + `features.py` + `model.py`)
- Mỗi người có một đối tượng `PersonTrackState` độc lập chứa hàng đợi `deque(maxlen=30)`.
- Cứ mỗi `frame_stride = 2` khung hợp lệ (nhịp lấy mẫu ~15 bước/giây ở 30 FPS), thêm 1 mẫu `FramePoseSample` vào hàng đợi và cập nhật chiều cao đứng tham chiếu (`ref_standing_h_px`) bằng trung bình trượt EMA khi người đang đứng thẳng toàn thân.
- Đủ tối thiểu **`min_warmup_steps = 8`** bước (`~0,5 giây` ở 30 FPS; HUD hiển thị `WARMUP x/8`; nếu chưa đủ 30 thì đệm trái bằng khung đầu để không tạo vận tốc nhảy ảo), hệ thống gom tất cả những người cần suy luận ở khung hình đó thành **1 mảng batch `(B, 30, 52)` duy nhất**:
  1. `build_features(raw_batch)` → `(B, 30, 108)` *(đã kiểm chứng khớp bit-for-bit với notebook: `max_abs_diff = 0.00e+00`)*.
  2. `standardize_features(feat_batch, mean, std)` → `(x - mean) / std` dùng đúng `mean`, `std` từ `fall_bilstm_v2.pt`.
  3. `classifier.predict_standardized_batch(std_batch)` → chạy 1 lần forward qua `ImprovedBiLSTM` + `sigmoid`, trả về xác suất `p ∈ [0, 1]` cho từng người.

### Bước 6 — Bộ lọc Động học Anti-ADL 3 Tầng & Máy trạng thái (`features.py` + `anti_adl.py`)
BiLSTM rất nhạy (như đã thấy trên SAFER OOD, Event Recall 100% nhưng dễ báo giả trên chuỗi sinh hoạt dài). Do đó, mỗi người đi qua **máy trạng thái 6 trạng thái** (`WARMUP`, `NORMAL`, `OCCLUDED`, `ADL FILTERED`, `VERIFYING`, `FALL DETECTED`) với **3 tầng lọc vật lý**:

1. **Tầng 1 — Động học chuyển trạng thái nhanh (`compute_window_kinematics` + `_has_rapid_fall_kinematics`):**
   - Dùng độ trễ đa bước `sustained_lag_steps = 4` (~0,27s ở 30 FPS) và chuẩn hóa theo thời gian thực (`eff_lag = max(dt * 15.0, 1.0)`, bỏ qua các cặp vượt khoảng trống che khuất `> 1,0s`) để nhiễu rung 1 frame hay đổi FPS camera không bao giờ tạo vận tốc giả.
   - Chỉ kích hoạt bộ nhớ xung động trên **đuôi gần nhất** (`recent_tail_steps = 5`) để một cú chuyển động cũ từ 2 giây trước không thể làm mới mãi bộ nhớ xung (`impulse_memory_seconds = 2,0s`).
   - Phải thỏa đồng thời 4 điều kiện vật lý của một cú ngã thật:
     - **Trước đó không nằm sẵn (`had_non_horizontal_prior`):** chặn hoàn toàn việc trở mình/lăn trên giường.
     - **Hông có di chuyển thực sự (`recent_hip_velocity >= 0,015` khi thấy hông):** chặn ngả lưng nhanh trên ghế xoay hoặc cúi đầu/vai xuống bàn làm việc khi hông đứng yên.
     - **Tốc độ khớp lõi đủ nhanh (`recent_core_velocity >= 0,085` body-lengths/bước):** chặn nằm xuống giường từ từ hoặc ngồi nhẹ.
     - **Kèm thay đổi tư thế nhanh:** tốc độ xoay thân dương (`recent_torso_angle_rate >= 0,085` rad/bước — chỉ tính chiều ngã xuống, bỏ qua chiều đứng dậy!) **HOẶC** tốc độ mở rộng tỷ lệ khung bao (`damped >= 0,070` và `raw >= 0,100`).
2. **Tầng 2 — Bền vững thời gian:**
   - Yêu cầu **`3` cửa sổ liên tiếp** (`consecutive_positive_windows = 3`) có xác suất BiLSTM `prob >= 0,4581` trong khi vẫn còn xung động nhanh (trong vòng `2,0s`).
3. **Tầng 3 — Xác minh tư thế nằm ngang sau va chạm (`_is_horizontal_posture`):**
   - Sau khi đủ 3 cửa sổ dương, hệ thống chuyển sang trạng thái `VERIFYING` và kiểm tra tối đa `6` bước tiếp theo (`post_impact_window_steps = 6`), yêu cầu tối thiểu **`3` bước ở tư thế nằm ngang** (`post_impact_min_horizontal_steps = 3`).
   - **Tư thế nằm ngang được nhận diện linh hoạt** theo 3 hình học:
     - Ngã ngang/chéo (`aspect >= 1,05` kèm thân nghiêng `>= 0,82 rad ≈ 47°` hoặc `torso_dy <= 0,25`).
     - Thân nghiêng mạnh (`torso_angle >= 1,00 rad ≈ 57°` và `aspect >= 0,78`).
     - Ngã dọc trục camera (`h_px / ref_standing_h_px <= 0,55` và `aspect >= 0,75`, bắt được cú ngã thẳng về phía trước/sau camera bị co ngắn chiều cao).
   - **Chặn bẫy ADL hình học thông minh:**
     - Chặn cúi nhặt đồ / nâng vật gập gối / quỳ gối buộc dây giày khi chân vẫn thẳng đứng (`leg_angle < 0,65 rad`, `leg_dy_ratio >= 0,42`, `leg_dy_scale_ratio >= 0,38`) — nhưng tự động bỏ qua luật chặn chân khi chiều cao bị co mạnh (`<= 0,46`) để không bỏ sót cú ngã nằm co chân trên sàn hay ngã ngửa dọc trục!
     - Khi mất hông (góc webcam chỉ thấy đầu–vai): chặn gật đầu/ngồi thẳng khi đường vai còn ngang (`sh_line_angle < 0,45`) mà đầu không nằm ngang sang một bên; vẫn cho phép phát hiện ngã nghiêng đầu–vai thực sự (`head_sh_angle ∈ [0,82, 2,35]` và `head_sh_dx_ratio >= 0,45` hoặc vai nghiêng `>= 0,65`).
   - Nếu trong lúc xác minh người đứng thẳng lại `>= 2` bước hoặc hết 6 bước không đạt → hủy báo động (`ADL FILTERED`).
   - Khi đã xác nhận ngã (`FALL DETECTED`): giữ cảnh báo tối thiểu `4,0s`, chỉ tự reset về `NORMAL` ("Recovered") khi người đứng thẳng lại liên tục `8` bước (`recovery_upright_steps = 8`).

### Bước 7 — Hiển thị HUD trực quan & Gửi cảnh báo Telegram bất đồng bộ (`visualizer.py` + `telegram_alert.py`)
1. `render_frame_overlay` vẽ khung xương COCO-17, khung bao đổi màu theo **6 trạng thái** (`Xanh lá = NORMAL`, `Cam = VERIFYING`, `Vàng xanh = ADL FILTERED`, `Đỏ = FALL DETECTED`, `Xám nhạt = WARMUP x/8`, `Xám đậm = OCCLUDED`), thanh đo xác suất có vạch trắng đánh dấu ngưỡng `0,4581`, nhãn trạng thái tự **kẹp sát mép phải khung hình** (`lbl_x1 = max(0, min(x1, w_img - tw - 10))`) để không bao giờ bị cắt chữ khi người đứng/ngã gần biên phải, banner đỏ `ALERT: FALL CONFIRMED` góc trên phải, và bảng HUD mờ góc trên trái (FPS, số người, thiết bị, nguồn camera, ngưỡng, trạng thái Telegram).
2. **Quan trọng:** Hệ thống vẽ overlay xong rồi mới gọi `alerter.trigger_alert(annotated_frame=annotated, ...)` để ảnh gửi về điện thoại người thân có sẵn khung đỏ, khớp xương, ID và xác suất rõ ràng.
3. Trong `TelegramAlertService`:
   - Kiểm tra **cooldown 60 giây riêng cho từng `person_id`** bằng `time.monotonic()` bên trong `threading.Lock` (tự dọn các ID hết hạn để tránh rò rỉ bộ nhớ khi chạy 24/7).
   - Mã hóa ảnh JPEG ngay trên luồng chính (`< 1 ms`), lưu bản sao cục bộ vào thư mục `alerts/`, rồi đẩy `AlertPayload` bất biến vào `queue.Queue(maxsize=32)` cho luồng nền **`TelegramAlertWorker`** gửi `HTTP POST` tới `https://api.telegram.org/bot<TOKEN>/sendPhoto`.
   - Nếu mã hóa JPEG lỗi hoặc hàng đợi đầy (`queue.Full`), tự động **hoàn tác (rollback) cooldown** để không đánh mất cơ hội báo động thật; mọi lỗi HTTP/mạng đều được che token (`_redact_token`) trước khi ghi log. Nếu chưa cấu hình `.env`, dịch vụ chạy chế độ `DRY-RUN` an toàn (không gọi HTTP, vẫn lưu ảnh vào `alerts/`).

## 3.3. Kết quả kiểm chứng trên Video thực tế
- **Video gia đình đa người (`test2.mp4`):** Hệ thống (mặc định `yolo11s-pose.pt` + `bytetrack_fall.yaml`) xác nhận chính xác **1 ca té ngã thật** của `Person #1` tại **`~11,87s`** với độ tin cậy **`conf = 0,995`**, **0 báo động giả** trên bé trai đứng cạnh, đạt tốc độ xử lý **`~42 FPS` trên Apple Silicon (`mps`)**.
- **Video cầu thang góc trần (`test3.mp4` — Giới hạn OOD đã ghi nhận):** Tình huống trẻ nhỏ ngồi xe tập đi tròn lăn xuống cầu thang dưới góc CCTV nhìn thẳng từ trần xuống (*top-down*). Vì tư thế đỉnh đầu kết hợp xe tập đi nằm hoàn toàn ngoài phân bố 3 bộ dữ liệu huấn luyện (SAFER / Kaggle / OCCU), dù tăng độ phân giải tracking (`--imgsz 1280 --det-conf 0.12`) giúp bám track ổn định hơn, xác suất BiLSTM thô vẫn thấp (`< 0,20`). Nhóm ghi nhận trung thực đây là **giới hạn ngoài miền (OOD limitation)** và đưa vào mục tiêu mở rộng góc quay/Domain Generalization ở giai đoạn Tuần 10–14.

---
---

# PHẦN 4: CHỨC NĂNG VÀ NHIỆM VỤ CỦA TỪNG FILE & TỪNG THƯ MỤC

## 4.1. Sơ đồ cây toàn bộ dự án hiện tại

```text
Fall_Detection_Carbon/
├── main.py                                  # Điểm khởi chạy CLI, pre-warmup mô hình & vòng lặp suy luận chính
├── config.py                                # Cấu hình tập trung (dataclass), nạp .env, chọn yolo11s/n & ngưỡng Anti-ADL
├── model.py                                 # Kiến trúc ImprovedBiLSTM & trình nạp fall_bilstm_v2.pt
├── features.py                              # Chuẩn hóa 52 chiều, đặc trưng 108 chiều & động học cửa sổ
├── anti_adl.py                              # Quản lý đa người (warmup=8), nối ID, bystander guard, blur-fall recovery (3,5s) & Anti-ADL 3 tầng
├── stream_loader.py                         # Đọc Webcam / RTSP (tự kết nối lại) / Video MP4
├── telegram_alert.py                        # Dịch vụ gửi ảnh cảnh báo Telegram đa luồng & cooldown 60s
├── visualizer.py                            # Vẽ khung xương, bbox, thanh xác suất, kẹp nhãn mép phải & HUD OpenCV
├── bytetrack_fall.yaml                      # Cấu hình ByteTrack tinh chỉnh riêng (new_track_thresh=0.18, track_buffer=45)
├── fall_bilstm_v2.pt                        # Checkpoint mô hình ImprovedBiLSTM v2 đã train (1,74 MB)
├── yolo11n-pose.pt                          # Trọng số YOLOv11n-Pose mặc định dự phòng theo repo (6,26 MB); tự ưu tiên yolo11s-pose.pt (20,37 MB, gitignored) nếu có cục bộ
├── fall_detection_v2_train_clean.ipynb      # Notebook huấn luyện & đánh giá sạch trên Colab GPU T4
├── requirements.txt                         # Danh sách thư viện Python cần cài đặt
├── .env                                     # Biến môi trường chứa Token/Chat ID Telegram thật (gitignored)
├── .env.example                             # File mẫu khai báo biến môi trường Telegram
├── .gitignore                               # Quy tắc loại trừ file bí mật, cache, ảnh cảnh báo & trọng số YOLO lớn khỏi Git
├── README.md                                # Tài liệu giới thiệu & hướng dẫn cài đặt, sử dụng trên GitHub
├── alerts/                                  # Thư mục tự động lưu ảnh chụp các ca té ngã đã xác nhận
│   └── .gitkeep                             # Giữ thư mục rỗng trong Git
├── docs/                                    # Thư mục tài liệu thuyết trình & giải thích kỹ thuật
│   └── KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md
└── tests/                                   # Bộ kiểm thử tự động ({{TEST_COUNT}} test pytest + 5 bước verify)
    ├── conftest.py
    ├── test_inference_pipeline.py
    ├── test_anti_adl_edge_cases.py
    ├── test_partial_body_and_occlusion.py
    ├── test_adversarial_adl_and_runtime.py
    ├── test_telegram_alert.py
    └── verify_pipeline.py
```

---

## 4.2. Chi tiết chức năng và nhiệm vụ của từng FILE

### A. Nhóm 8 file mã nguồn lõi (Core Runtime System)

| File | Nhiệm vụ cốt lõi | Các lớp / hàm chính bên trong |
| :--- | :--- | :--- |
| **`main.py`** | **Nhạc trưởng điều phối toàn hệ thống & giao diện dòng lệnh (CLI).** Kết nối toàn bộ các module, pre-warmup mô hình trước frame 1, chạy vòng lặp đọc frame → YOLO Pose → Tracker/BiLSTM/Anti-ADL → Visualizer → Telegram → ghi video đầu ra `.mp4` (nếu bật `--save-output`). | `FallDetectionEngine` (`__init__`, `_pre_warmup_models`, `_extract_tracked_poses`, `run`), `parse_args`, `setup_logging`, `main`. Hỗ trợ đầy đủ cờ `--source`, `--checkpoint`, `--yolo-weights`, `--imgsz`, `--det-conf`, `--tracker`, `--warmup-steps`, `--device`, `--threshold`, `--telegram-token`, `--telegram-chat-id`, `--no-telegram`, `--no-display`, `--save-output`. |
| **`config.py`** | **Trung tâm quản lý cấu hình & nạp biến môi trường `.env`.** Tự ưu tiên `yolo11s-pose.pt` (lùi về `yolo11n-pose.pt`), trỏ mặc định `bytetrack_fall.yaml`, đặt `det_conf = 0,15`, `min_warmup_steps = 8`, `blur_fall_relink_seconds = 3,5s`, và tập trung toàn bộ ngưỡng Anti-ADL, Telegram, hiển thị vào một chỗ duy nhất. | `_load_dotenv`, `PoseTrackingConfig`, `BiLSTMConfig`, `AntiADLConfig`, `TelegramConfig`, `DisplayConfig`, `SystemConfig` (kèm property `source_label` tự động ẩn mật khẩu URL camera). |
| **`model.py`** | **Định nghĩa kiến trúc mạng `ImprovedBiLSTM` & bộ nạp checkpoint `fall_bilstm_v2.pt`.** Đảm bảo kiến trúc lúc chạy thật giống hệt notebook huấn luyện, kiểm tra `feature_schema`, tự chọn GPU/MPS/CPU và thực thi suy luận theo batch. | `EXPECTED_FEATURE_SCHEMA`, `resolve_device`, `ImprovedBiLSTM`, `CheckpointMetadata`, `FallBiLSTMClassifier` (`predict_standardized_batch`). |
| **`features.py`** | **Xây dựng đặc trưng 108 chiều khớp bit-for-bit với Colab & tính toán động học cho Anti-ADL.** Là cầu nối toán học giữa tọa độ pixel của YOLO và vector đầu vào của BiLSTM + bộ lọc vật lý. | `normalize_frame` (52 chiều), `build_features` (108 chiều), `standardize_features`, `FramePoseSample`, `extract_frame_sample` (lọc nhiễu + góc thân/đầu-vai/đường vai/chân), `WindowKinematics`, `compute_window_kinematics` (vận tốc lõi, tốc độ xoay thân, tốc độ đổi tỷ lệ khung, kiểm tra nằm sẵn, tốc độ hông). |
| **`anti_adl.py`** | **Bộ não quản lý đa người, nối ID & bộ lọc chống báo động giả 3 tầng.** Duy trì cửa sổ trượt độc lập cho từng người (warmup 8 bước), gom batch suy luận BiLSTM, chống cướp ID người đứng cạnh, phục hồi ngã mờ chuyển động (`3,5s`) và điều khiển máy trạng thái xác nhận ngã / phục hồi. | `PersonStatus` (6 trạng thái), `FallConfirmationEvent`, `PersonRenderInfo`, `PersonTrackState` (`build_raw_window`), `MultiPersonFallTracker` (`_update_standing_reference`, `_is_horizontal_posture`, `_is_upright_posture`, `_has_rapid_fall_kinematics`, `_update_track_decision`, `_try_relink_switched_track`, `process_detections`). |
| **`stream_loader.py`** | **Bộ đọc luồng video hợp nhất, chống trễ và tự phục hồi kết nối.** Chuẩn hóa mọi đầu vào (Webcam, RTSP/RTMP/HTTP, file video cục bộ) thành chung 1 giao diện `.read()` an toàn đa luồng. | `redact_url_credentials`, `normalize_video_source`, `VideoStreamReader` (context manager `with`, luồng nền `_rtsp_reader_loop` tự reconnect, khóa `_cap_lock` tránh xung đột C++ khi đóng luồng). |
| **`telegram_alert.py`** | **Dịch vụ gửi cảnh báo ảnh Telegram bất đồng bộ & chống spam.** Đảm bảo gửi ảnh chụp nhanh kèm chú thích Markdown chi tiết mà không làm khựng vòng lặp video, giữ chặt cooldown 60 giây cho từng ID người. | `AlertPayload`, `TelegramAlertService` (`trigger_alert`, `cooldown_remaining`, `_prune_expired_cooldowns_locked`, `_rollback_cooldown`, `_redact_token`, `_sanitize_md_code`, `_send_telegram_photo`, `_worker_loop`, `close`). |
| **`visualizer.py`** | **Lớp hiển thị đồ họa thời gian thực trên OpenCV.** Biến dữ liệu thô của tracker thành khung hình trực quan dễ quan sát cho người vận hành và cho ảnh chụp gửi Telegram, đồng thời kẹp nhãn sát biên phải chống cắt chữ. | `COCO_SKELETON_EDGES`, `STATUS_COLORS`, `draw_person_skeleton`, `render_frame_overlay` (vẽ xương, bbox đổi màu, thanh xác suất + vạch ngưỡng, nhãn trạng thái kẹp mép phải, banner đỏ báo ngã và bảng HUD). |

---

### B. Nhóm file mô hình, huấn luyện & cấu hình dự án

| File | Nhiệm vụ cụ thể |
| :--- | :--- |
| **`bytetrack_fall.yaml`** | File cấu hình ByteTrack tinh chỉnh riêng cho bài toán té ngã (`track_high_thresh = 0.18`, `track_low_thresh = 0.08`, `new_track_thresh = 0.18`, `track_buffer = 45`, `match_thresh = 0.8`) giúp bám track tốt hơn với đối tượng nhỏ, che khuất hoặc ngã đột ngột. |
| **`fall_bilstm_v2.pt`** | File checkpoint mô hình `ImprovedBiLSTM` (`1,74 MB`) xuất ra từ Cell 15 của notebook. Chứa trọng số 30 tensor (`432.034` tham số) cùng toàn bộ metadata (`mean`, `std`, `threshold=0,4581`, `seq_len=30`, `frame_stride=2`, `feature_schema`, `cfg`, `test_metrics`). |
| **`yolo11n-pose.pt`** *(+ tùy chọn `yolo11s-pose.pt`)* | `yolo11n-pose.pt` (`6,26 MB`) được track sẵn trong Git làm trọng số dự phòng siêu nhẹ. Nếu máy cục bộ có **`yolo11s-pose.pt`** (`20,37 MB`, gitignored), `config.py` tự động ưu tiên dùng bản `s` để trích 17 khớp xương sắc nét hơn mà vẫn đạt `~42 FPS` trên Apple MPS. |
| **`fall_detection_v2_train_clean.ipynb`** | Notebook huấn luyện và đánh giá bản sạch (16 cell) dùng để tái lập 100% quy trình huấn luyện trên Google Colab GPU T4 từ 3 bộ dữ liệu và xuất ra `fall_bilstm_v2.pt`. |
| **`requirements.txt`** | Khai báo 5 thư viện lõi cần để chạy hệ thống: `torch>=2.1.0`, `ultralytics>=8.3.0`, `opencv-python>=4.8.0`, `numpy>=1.24.0`, `requests>=2.31.0`. |
| **`.env`** | Lưu thông tin nhạy cảm thật trên máy cục bộ (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`). File này được `.gitignore` chặn tuyệt đối để không bao giờ đẩy lên GitHub. |
| **`.env.example`** | File mẫu công khai hướng dẫn người dùng mới tạo file `.env` và điền Token từ `@BotFather`, Chat ID từ `@userinfobot`. |
| **`.gitignore`** | Chặn đưa lên Git các file bí mật (`.env`), bộ nhớ đệm Python (`__pycache__/`, `.pytest_cache/`), môi trường ảo (`.venv/`), rác hệ điều hành (`.DS_Store`), ảnh chụp cảnh báo (`alerts/*` trừ `.gitkeep`), video xuất (`.mp4`, `.avi`, `.mov`) và các trọng số YOLO Pose bản lớn (`yolo11s/m/l/x-pose.pt`, giữ lại `yolo11n-pose.pt`). |
| **`README.md`** | Trang tài liệu tổng quan chuyên nghiệp của kho lưu trữ GitHub: giới thiệu kiến trúc, bảng kết quả huấn luyện & kiểm chứng video thực tế, cấu trúc thư mục, hướng dẫn cài đặt nhanh, câu lệnh CLI và cách chạy kiểm thử. |

---

## 4.3. Chi tiết chức năng và nhiệm vụ của từng THƯ MỤC

### 1. Thư mục `alerts/`
- **Nhiệm vụ:** Lưu tự động các ảnh chụp khung hình đã gắn nhãn (`fall_person<ID>_<YYYYMMDD_HHMMSS_ms_seq>.jpg`) mỗi khi có một ca té ngã được xác nhận — hoạt động ngay cả khi tắt mạng hoặc chạy ở chế độ chưa nhập token Telegram (dry-run).
- **File bên trong:** `.gitkeep` giúp Git giữ lại cấu trúc thư mục `alerts/` trong khi `.gitignore` bỏ qua toàn bộ ảnh `.jpg` sinh ra lúc chạy thực tế.

### 2. Thư mục `docs/`
- **Nhiệm vụ:** Lưu trữ tài liệu thuyết trình, báo cáo và hướng dẫn giải thích kỹ thuật phục vụ bảo vệ đồ án.
- **File bên trong:** `KICH_BAN_THUYET_TRINH_VA_GIAI_THICH_IPYNB.md` (chính là tài liệu này).

### 3. Thư mục `tests/` — Bộ kiểm thử chất lượng tự động (**{{TEST_COUNT}} test `pytest`** + **5 bước `verify_pipeline.py`**)
Thư mục này đảm bảo mọi thay đổi trong thuật toán đều không làm hỏng khả năng bắt ngã thật hay tạo ra báo động giả mới:

| File trong `tests/` | Nhiệm vụ kiểm thử cụ thể |
| :--- | :--- |
| **`conftest.py`** *(250 dòng)* | Cung cấp các fixture dùng chung cho pytest: `StubBiLSTMClassifier` (mô hình giả lập xác suất cố định như `p = 0,95` để ép kiểm tra sức chịu đựng của riêng bộ lọc Anti-ADL), bộ sinh khung xương cơ sinh học (`make_pose`) và bộ sinh video pixel thực tế (`build_real_pixel_video`). |
| **`test_inference_pipeline.py`** *(251 dòng)* | Kiểm thử luồng suy luận end-to-end trên cả chuỗi keypoint lẫn video pixel thực tế: ngã thật vs không ngã, cô lập độc lập nhiều người cùng khung hình và kiểm tra cơ chế nối lại ID khi ByteTrack đổi ID giữa cú ngã. |
| **`test_anti_adl_edge_cases.py`** *(248 dòng)* | Kiểm thử các tình huống sinh hoạt dễ gây báo giả kinh điển: ngồi xuống ghế nhanh, cúi nhanh nhặt đồ dưới sàn, ngồi xổm sâu, nằm xuống chậm có kiểm soát (cả keypoint & video thật), che khuất nặng (`conf < 0,20`) và nhiễu giật khớp 1 frame. |
| **`test_partial_body_and_occlusion.py`** *(1.110 dòng)* | Kiểm thử chuyên sâu **ngã nửa thân & che khuất** trên cả mô hình thật `fall_bilstm_v2.pt` và `StubBiLSTMClassifier(0.95)`: (1) Phải bắt được ngã khi mất chân/gối ngoài khung hình, chân khuất sau bàn/giường, ngã từ xe lăn, hoặc chỉ còn 6–8 khớp thân trên; (2) Không được báo giả khi ngồi trước webcam cúi gần màn hình, vươn tay, ngả ghế hay gật đầu nhanh. |
| **`test_adversarial_adl_and_runtime.py`** *(1.329 dòng)* | Kiểm thử các bẫy ADL khó (quỳ một gối buộc dây giày, ngồi bệt sàn, trở mình khi đang nằm trên giường, ngả ghế 45°–50°, nhảy tại chỗ, cúi gập gối 60° + lưng 75°), bảo vệ chống cướp ID người đứng cạnh, phục hồi ngã mờ chuyển động (`3,5s`), va chạm 2 người cắt ngang đường đi, dọn rác track mất dấu, giá trị số bất thường (`+inf`), lỗi RTSP/URL/IPv6 và kẹp nhãn mép phải `visualizer.py`. |
| **`test_telegram_alert.py`** *(287 dòng)* | Mock HTTP API của Telegram (`requests.post`) để kiểm tra: gửi ảnh trên luồng nền, đúng định dạng JPEG & caption Markdown, cooldown 60 giây nghiêm ngặt & độc lập theo từng `person_id`, chế độ tắt/dry-run không gọi mạng, xử lý lỗi HTTP 4xx/5xx/timeout, đầy hàng đợi (`queue.Full`) và an toàn đa luồng. |
| **`verify_pipeline.py`** *(416 dòng)* | Kịch bản xác minh độc lập 5 bước (`python3 tests/verify_pipeline.py`): (1) Kiểm tra tái dựng `fall_bilstm_v2.pt`, (2) Chứng minh `normalize_frame` & `build_features` khớp **bit-for-bit (`max_abs_diff = 0.0`)** với notebook Colab, (3) Kiểm tra đa người + Anti-ADL, (4) Kiểm tra Telegram + cooldown 60s, (5) Chạy trọn gói `FallDetectionEngine` trên video pixel thật với YOLOv11-Pose mặc định. |

---
---

# PHẦN 5: BỘ CÂU HỎI PHẢN BIỆN THƯỜNG GẶP (HUẤN LUYỆN & HỆ THỐNG)

1. **Tại sao phải chia dữ liệu bằng `StratifiedGroupKFold` thay vì `train_test_split` thông thường?**
   > Vì 1 video cắt ra hàng chục đến hàng nghìn cửa sổ trượt chồng lấn 50%. Nếu chia ngẫu nhiên theo cửa sổ, các khung gần giống hệt nhau của cùng một video sẽ rơi vào cả Train và Test gây **rò rỉ dữ liệu (data leakage)** làm điểm ảo cao. `StratifiedGroupKFold` ép toàn bộ cửa sổ cùng 1 cảnh (kể cả đa góc máy SAFER sau khi cắt hậu tố `_Camera_`, `_cam`, `_d`) nằm trọn trong 1 tập, đồng thời giữ đều tỷ lệ cả 3 nguồn × 2 nhãn nhờ `strat_target = source_ids * 2 + y_all`.

2. **Tại sao dùng `pos_weight = sqrt(neg / pos)` thay vì `neg / pos`?**
   > Dữ liệu mất cân bằng gần `1 : 14,75`. Nếu đặt `pos_weight ≈ 15`, mô hình bị phạt quá nặng mỗi khi bỏ sót nên sẽ đoán "Ngã" tràn lan, làm Precision tụt rất sâu. Dùng căn bậc hai ($\approx 3,84$) là điểm cân bằng hợp lý giúp giữ Recall cao (`87,66%`) mà Precision vẫn đạt `71,18%`.

3. **Tại sao chọn ngưỡng `0,4581` theo F2-score chứ không để mặc định `0,5` hay tối ưu F1?**
   > Trong bài toán an toàn/y tế, **bỏ sót người ngã (FN) nguy hiểm hơn báo nhầm (FP)**. Công thức F2 đặt trọng số cho Recall gấp 4 lần Precision nên chọn ngưỡng `0,4581` (tính hoàn toàn trên Validation, không nhìn vào Test) để ưu tiên bắt đủ cú ngã, sau đó phần báo giả được lọc tiếp ở tầng Anti-ADL.

4. **`FEATURE_SCHEMA` ở đầu notebook sinh ra từ đâu và dùng để làm gì?**
   > Đó không phải output tự sinh mà là **chuỗi định danh cấu trúc** do nhóm tự định nghĩa cho 10 nhóm kênh nối trong hàm `build_features` (`34 + 17 + 17 + 1 + 34 + 1 + 1 + 1 + 1 + 1 = 108` chiều). Khi lưu vào `fall_bilstm_v2.pt`, file `model.py` sẽ đối chiếu trực tiếp với `EXPECTED_FEATURE_SCHEMA` lúc khởi chạy hệ thống thực tế để bảo đảm 100% không bị lệch thứ tự đặc trưng giữa bản train và bản deploy.

5. **Tại sao phải gói cả `mean`, `std`, `threshold`, `cfg` vào trong `fall_bilstm_v2.pt` thay vì chỉ lưu `state_dict`?**
   > Vì mô hình học sâu chỉ dự đoán đúng nếu đầu vào lúc suy luận được chuẩn hóa bằng **đúng `mean` và `std` của tập Train** và so với **đúng ngưỡng F2** của phiên bản đó. Đóng gói tất cả 12 thông số vào 1 file `.pt` duy nhất giúp hệ thống tránh hoàn toàn lỗi cấu hình lệch tay và cho phép nâng cấp mô hình mới chỉ bằng cách thay 1 file duy nhất.

6. **Tại sao trên tập SAFER Non-Lab (OOD) Precision chỉ còn `23,45%` trong khi Event Recall vẫn `100%`?**
   > Vì mô hình vẫn nhận diện được bản chất chuyển động ngã nên bắt trúng **100% sự kiện ngã thật** ngoài phòng lab (`ROC-AUC = 0,9008`). Tuy nhiên khi đổi môi trường ngoài lab (*domain shift*) và chạy trên video sinh hoạt rất dài có hàng nghìn cửa sổ bình thường, chỉ cần tỷ lệ báo giả cấp cửa sổ nhích lên vài phần trăm là số FP đã lấn át TP kéo Precision tụt xuống `23,45%`. Điều này khẳng định vai trò bắt buộc của bộ lọc động học Anti-ADL khi triển khai và các nâng cấp Tuần 10–14 (Focal Loss, Hard Negative Mining, Domain Augmentation).

7. **Tại sao khi che khuất nặng (`vis < 0,35`), Recall (`90,91%`) lại cao hơn nhóm rõ nét (`vis >= 0,65`: `87,59%`)?**
   > Có 2 nguyên nhân: (1) Augmentation giả lập che khuất (xóa 1–5 khớp nửa sau cửa sổ) trong `FallDataset` giúp mô hình rất bền trước tình huống mất khớp; (2) Nhóm `vis < 0,35` có cỡ mẫu nhỏ hơn nhiều (`n = 781` so với `67.197`) và tập trung tỷ trọng cao các mẫu từ tập OCCU có động tác ngã rõ ràng hơn chuỗi sinh hoạt phức tạp của SAFER.

8. **Tại sao khi tính góc nghiêng thân `torso_angle` phải nhân `aspect` vào `dx`?**
   > Vì `normalize_frame` đã chia trục ngang $x$ cho chiều rộng $w$ và trục dọc $y$ cho chiều cao $h$, khiến hai trục bị méo tỷ lệ khác nhau. Nhân `dx` với `aspect = w / h` giúp khôi phục lại đúng tỷ lệ hình học thực giữa phương ngang và phương dọc trước khi tính $\theta = \arctan2(|dx|, dy)$.

9. **Hệ thống xử lý thế nào khi người bị che chân (chỉ thấy nửa thân trên trên webcam) hoặc gửi Telegram có làm giật video không?**
   > - Về **nửa thân/che chân:** `extract_frame_sample` lọc nhiễu dựa trên `mean_conf_valid` (trung bình trên các khớp nhìn thấy) kết hợp `valid_count >= 4`, nên không loại nhầm người bị mất khớp chân; đồng thời `anti_adl.py` có nhánh riêng cho trường hợp thiếu chân hoặc thiếu hông để vừa bắt được ngã nửa thân vừa chặn các động tác ngồi cúi/gật đầu trước webcam.
   > - Về **tốc độ khi gửi Telegram:** Ảnh được nén JPEG mất dưới 1 ms trên luồng chính rồi đẩy vào `Queue` cho luồng nền `TelegramAlertWorker` thực hiện gọi mạng HTTP `sendPhoto`, kèm cooldown 60 giây riêng cho từng người — nên quá trình gửi cảnh báo **không bao giờ làm tụt FPS hay đứng khung hình video**.

10. **Trên video thực tế có gặp trường hợp mất dấu do mờ chuyển động (motion blur) hoặc tình huống ngoài miền (OOD) nào chưa bắt được không?**
    > - **Xử lý mờ chuyển động & người đứng cạnh (`test2.mp4`):** Nhờ nâng cấp ưu tiên `yolo11s-pose.pt` (fallback `yolo11n-pose.pt`), cấu hình `bytetrack_fall.yaml` (`new_track_thresh = 0,18`, `track_buffer = 45`, `det_conf = 0,15`), bảo vệ chống cướp ID người đứng cạnh và cơ chế **phục hồi ngã mờ chuyển động (`blur_fall_relink_seconds = 3,5s`)**, hệ thống bắt chính xác cú ngã của `Person #1` tại `~11,87s` (`conf = 0,995`), `0` báo giả trên người đứng cạnh ở `~42 FPS` trên Apple MPS.
    > - **Giới hạn OOD ghi nhận trung thực (`test3.mp4`):** Với tình huống trẻ nhỏ ngồi xe tập đi tròn lăn xuống cầu thang dưới góc CCTV nhìn thẳng từ trần xuống (*top-down*), hình học khớp bị ép đỉnh đầu và che bởi khung xe nằm ngoài phân bố 3 bộ dữ liệu huấn luyện (SAFER/Kaggle/OCCU). Dù có thể cải thiện bám track bằng `--imgsz 1280 --det-conf 0.12`, xác suất BiLSTM vẫn thấp (`< 0,20`) — đây là lý do nhóm đưa Domain Generalization và tăng cường góc quay vào trọng tâm Tuần 10–14 thay vì chỉnh ngưỡng thủ công cho riêng 1 clip.
