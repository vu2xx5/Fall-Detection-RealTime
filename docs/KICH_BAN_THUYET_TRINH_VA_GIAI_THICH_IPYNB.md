# Kịch Bản Thuyết Trình Giữa Kỳ & Giải Thích Chi Tiết File Huấn Luyện (`.ipynb`)

- **Đề tài:** Hệ thống Phát hiện Té ngã và Cảnh báo Thời gian thực *(Real-Time Multi-Person Fall Detection & Telegram Alert)*
- **Học phần:** Chuyên đề Tốt nghiệp Khoa học Dữ liệu (KHDL) — Báo cáo Giữa kỳ (Mốc 3)
- **GVHD:** Thầy Lê Xuân Hiền
- **Nhóm thực hiện:** Trần Quang Vũ · Trần Quang Minh · Nguyễn Minh Quân
- **Thời lượng thuyết trình mục tiêu:** **10 phút** (10 slide, trung bình ~1 phút/slide)

---

# PHẦN 1: LỜI THUYẾT TRÌNH 10 SLIDE (~10 PHÚT)

> **Mẹo trình bày cho nhóm (3 người):**
> - **Thành viên 1 (Slide 1 – 3, ~3 phút):** Mở đầu, bài toán & kiến trúc hệ thống thực tế.
> - **Thành viên 2 (Slide 4 – 6, ~3,5 phút):** Dữ liệu đa nguồn, 108 đặc trưng, mô hình `ImprovedBiLSTM` & kết quả Test.
> - **Thành viên 3 (Slide 7 – 10, ~3,5 phút):** Phân tích lỗi OOD, bộ lọc Anti-ADL, đề xuất nâng cao & lộ trình Tuần 10–14.
> - Nói chậm, rõ chữ, nhìn khán giả/thầy cô; **không đọc lại nguyên văn từng chữ trên slide** mà chỉ vào con số nổi bật rồi giải thích ngắn gọn.

---

### Slide 1 — Trang bìa (~30 giây)
**Lời thuyết trình:**
> "Em xin chào thầy và các bạn. Em đại diện nhóm gồm Trần Quang Vũ, Trần Quang Minh và Nguyễn Minh Quân, dưới sự hướng dẫn của thầy Lê Xuân Hiền, xin trình bày báo cáo giữa kỳ đề tài: **Hệ thống Phát hiện Té ngã và Cảnh báo Thời gian thực**.
> Hệ thống kết hợp **YOLOv11-Pose**, mô hình chuỗi thời gian **ImprovedBiLSTM**, bộ lọc động học **Anti-ADL** và gửi cảnh báo ảnh trực tiếp qua **Telegram**."

---

### Slide 2 — Bài toán & Thách thức Thực tế (~50 giây)
**Lời thuyết trình:**
> "Mục tiêu của nhóm là biến camera thông thường — như webcam hay camera RTSP — thành hệ thống giám sát té ngã 24/7 cho nhiều người cùng lúc và báo ngay về điện thoại qua Telegram.
>
> Tuy nhiên, khi đưa từ phòng lab ra thực tế, nhóm gặp **4 thách thức chính**:
> 1. Hệ thống phải chạy thời gian thực, độ trễ thấp.
> 2. Dữ liệu mất cân bằng rất mạnh: số mẫu bình thường gấp gần **15 lần** số mẫu té ngã.
> 3. Rất dễ **báo động giả** từ các sinh hoạt hàng ngày như ngồi xuống ghế, cúi nhặt đồ hay nằm xuống giường chậm.
> 4. Khi người bị che khuất một phần cơ thể, hoặc đổi góc quay và ánh sáng ngoài phòng lab, độ chính xác mô hình thường bị tụt mạnh."

*Chuyển ý:* *"Để giải quyết các thách thức này, nhóm xây dựng kiến trúc hệ thống như ở trang tiếp theo."*

---

### Slide 3 — Kiến trúc Hệ thống End-to-End (~1 phút)
**Lời thuyết trình:**
> "Đây là luồng xử lý khép kín gồm **5 bước** đang chạy thực tế trong mã nguồn của nhóm:
> - **Bước 1:** Đọc luồng video từ Webcam hoặc camera RTSP ở độ trễ thấp, có cơ chế tự kết nối lại nếu mất mạng.
> - **Bước 2:** Dùng **YOLOv11n-Pose** trích xuất 17 khớp xương cơ thể cho từng người và theo dõi bằng **ByteTrack**. Nhóm viết thêm cơ chế tự nối lại ID trong 1 giây, vì khi người ngã đột ngột, khung bao chuyển từ đứng sang ngang khiến tracker hay bị đổi ID.
> - **Bước 3:** Với mỗi người, hệ thống gom thành một cửa sổ trượt **30 bước**, lấy cách 2 khung hình (tương đương khoảng 2 giây chuyển động) và biến đổi thành **108 đặc trưng**.
> - **Bước 4:** Đưa vào mô hình **ImprovedBiLSTM** để dự đoán xác suất té ngã, dùng ngưỡng **0,4581** tối ưu theo F2-score.
> - **Bước 5:** Thay vì báo động ngay, kết quả đi qua **bộ lọc động học Anti-ADL** để loại báo giả, sau đó mới gửi ảnh chụp kèm thông tin về Telegram với thời gian nghỉ 60 giây cho mỗi người."

*Chuyển ý:* *"Tiếp theo, mời bạn [Tên thành viên 2] trình bày phần dữ liệu và mô hình huấn luyện."*

---

### Slide 4 — Dữ liệu Đa nguồn & Chia tách Chống Rò rỉ (~1 phút)
**Lời thuyết trình:**
> "Để mô hình học được nhiều tình huống khác nhau, nhóm gộp **3 bộ dữ liệu** với tổng cộng **298.140 cửa sổ** và **7.098 nhóm video**:
> - **SAFER** chiếm lớn nhất với **96,42%** (287.474 cửa sổ), gồm cả người bình thường và người đi xe lăn, quay từ nhiều góc máy.
> - **Kaggle Fall-Video** chiếm **2,33%** (6.959 cửa sổ), cân bằng khá tốt giữa ngã và không ngã.
> - **OCCU** chiếm **1,24%** (3.707 cửa sổ, 60 nhóm video), đây là tập có mức độ che khuất rất mạnh (tỷ lệ khớp nhìn thấy trung bình chỉ 0,713).
>
> Điểm quan trọng nhất ở bước này là cách chia dữ liệu: nhóm dùng **StratifiedGroupKFold 5-fold (seed 42)** chia theo **nhóm video** và phân tầng theo cả nguồn lẫn nhãn. Nhờ vậy, các khung hình từ cùng một video hay cùng một cảnh quay đa góc máy tuyệt đối không nằm chung ở cả tập Train và tập Test. Tập Test gồm **69.169 cửa sổ** thuộc **1.417 video độc lập**."

*Chuyển ý:* *"Từ dữ liệu khung xương đầu vào, nhóm thiết kế đặc trưng và mô hình như sau."*

---

### Slide 5 — Đặc trưng 108 Chiều & Kiến trúc ImprovedBiLSTM (~1 phút 10 giây)
**Lời thuyết trình:**
> "Ở mỗi khung hình, từ 17 khớp xương, nhóm xây dựng **108 đặc trưng động học** bất biến với vị trí và khoảng cách camera:
> - **34 chiều** tọa độ $(x, y)$ chuẩn hóa theo khung bao của chính người đó.
> - **34 chiều** độ tin cậy và mặt nạ che khuất (chỉ giữ khớp có độ tin cậy từ 0,20 trở lên).
> - **34 chiều** vận tốc dịch chuyển từng khớp giữa hai bước liên tiếp.
> - **6 chiều** đặc trưng tổng hợp gồm: tỷ lệ khung bao rộng/cao, góc nghiêng thân người, tốc độ đổi góc, tốc độ đổi tỷ lệ khung, tỷ lệ khớp nhìn thấy và độ tin cậy trung bình.
>
> Về mô hình, nhóm dùng **ImprovedBiLSTM**: đầu vào 108 chiều qua lớp chiếu xuống 96 chiều, đi qua **BiLSTM 2 tầng** cho ra 192 chiều, rồi gộp hai nhánh **Additive Tanh Attention** và **Temporal Max-Pooling** thành 384 chiều trước khi phân loại. Toàn bộ mô hình chỉ có khoảng **432 nghìn tham số**, nặng **1,74 MB** nên chạy thời gian thực rất nhẹ.
>
> Khi huấn luyện, nhóm dùng tăng cường dữ liệu lật trái phải và **giả lập che khuất** (xóa ngẫu nhiên 1 đến 5 khớp ở nửa sau cửa sổ), cân bằng hàm mất mát bằng `pos_weight = √(neg/pos)`, dừng sớm tại **best epoch 11/19** và chọn ngưỡng theo **F2-score** để ưu tiên không bỏ sót cú ngã."

*Chuyển ý:* *"Kết quả đánh giá của mô hình trên tập Test được thể hiện ở trang tiếp theo."*

---

### Slide 6 — Kết quả Đánh giá trên Tập Test Nội bộ (~1 phút)
**Lời thuyết trình:**
> "Trên toàn bộ **69.169 cửa sổ** của tập Test nội bộ, mô hình đạt kết quả khá tốt:
> - **Event Recall đạt 97,70%** — nghĩa là gần như không bỏ sót sự kiện ngã thật nào ở cấp độ video.
> - **ROC-AUC đạt 0,9838**, **PR-AUC đạt 0,8875**, và **F1-score đạt 78,56%** (với Recall 87,66% và Precision 71,18%).
>
> Khi tách riêng theo 3 nguồn dữ liệu ở bảng và biểu đồ bên dưới:
> - Trên **Kaggle**, mô hình đạt cao nhất với F1 **91,44%** và PR-AUC **98,14%**.
> - Trên **OCCU** — tập che khuất mạnh — Event Recall đạt **100%**, ROC-AUC **0,9957** và F1 **78,97%**.
> - Trên **SAFER**, Event Recall vẫn đạt **100%**, nhưng Precision thấp hơn (**68,88%**) do video dài có rất nhiều động tác sinh hoạt thường ngày dễ gây nhầm."

*Chuyển ý:* *"Tuy kết quả nội bộ tốt, nhưng nhóm đã đi sâu phân tích lỗi và kiểm thử ngoài phòng lab — mời bạn [Tên thành viên 3] trình bày tiếp."*

---

### Slide 7 — Phân tích Lỗi & Kiểm thử Ngoài Miền (OOD) (~1 phút 15 giây)
**Lời thuyết trình:**
> "Nhìn vào ma trận nhầm lẫn bên trái, mô hình dự đoán sai chủ yếu là **báo động giả**: có **1.513 mẫu FP**, cao gấp gần **3 lần** số mẫu bỏ sót (526 FN). Tuy nhiên trên gần 65 nghìn cửa sổ bình thường, tỷ lệ báo giả cấp cửa sổ (FPR) thực chất chỉ là **2,33%**.
>
> Điểm tích cực là ở khối giữa phía trên: khi khớp bị che khuất nặng (`vis < 0,35`), Recall vẫn đạt **90,91%** — chứng tỏ kỹ thuật giả lập che khuất khi huấn luyện phát huy tác dụng. (Recall hai nhóm che khuất cao hơn mức 87,59% của nhóm rõ nét một phần vì cỡ mẫu nhỏ hơn và tập trung nhiều cú ngã rõ nét từ bộ OCCU).
>
> Thách thức lớn nhất nằm ở tập **SAFER Non-Lab (OOD)** quay ngoài phòng lab: mô hình vẫn bắt trúng **100% sự kiện ngã** (Recall cấp cửa sổ 76,61%, ROC-AUC 0,9008), nhưng **Precision tụt mạnh từ 68,88% xuống chỉ còn 23,45%** — giảm hơn 45 điểm phần trăm.
> Nguyên nhân chính là do **domain shift** khi đổi môi trường ngoài lab, lệch tỷ lệ nguồn (SAFER chiếm 96,4%) và các chuỗi hoạt động thường ngày kéo dài gây tích lũy báo giả. Vì vậy nhóm bắt buộc phải bổ sung bộ lọc hậu xử lý **Anti-ADL** ở trang 8."

---

### Slide 8 — Bộ lọc Động học Anti-ADL & Kiểm thử Thực tế (~1 phút)
**Lời thuyết trình:**
> "Để chặn báo động giả trước khi gửi Telegram, nhóm xây dựng **bộ lọc động học Anti-ADL gồm 3 tầng**:
> - **Tầng 1 — Động học nhanh:** Kiểm tra vận tốc trục thân (đầu–vai–hông) phải từ **0,085** trở lên, kèm tốc độ xoay thân hoặc mở rộng khung bao nhanh. Tầng này loại ngay các hành động nằm xuống từ từ hay ngồi nhẹ.
> - **Tầng 2 — Bền vững thời gian:** Yêu cầu có ít nhất **3 cửa sổ liên tiếp** vượt ngưỡng và người phải giữ tư thế nằm ngang sau va chạm (tối thiểu 3/6 bước), giúp loại bỏ các cú cúi người rồi đứng dậy ngay.
> - **Tầng 3 — Chống nhiễu & đứt ID:** Tự bỏ qua khung hình bị che khuất nặng (`conf < 0,20`) và tự nối lại ID ByteTrack trong 1 giây nếu tracker bị nhảy ID lúc ngã.
>
> Nhóm đã viết bộ **kiểm thử kịch bản tự động (Unit Test)** với 5 kịch bản tổng hợp và video xoay thực tế: hệ thống đạt **5/5**, xác nhận đúng 100% cú ngã nhanh và **0 báo giả** khi ngồi, cúi, nằm chậm hay che khuất. *(Lưu ý: đây là kết quả Unit Test kịch bản; giai đoạn tới nhóm sẽ kiểm thử định lượng Anti-ADL trực tiếp trên toàn tập OOD)*."

---

### Slide 9 — Đề xuất Kỹ thuật Học sâu Nâng cao (Tuần 10–14) (~1 phút)
**Lời thuyết trình:**
> "Dựa trực tiếp vào các lỗi vừa phân tích, ở giai đoạn **Tuần 10 đến 14**, nhóm đề xuất **4 nâng cấp kỹ thuật chính**:
> 1. **Nâng cấp kiến trúc lên ST-GCN hoặc Skeleton Transformer:** Thay vì coi 17 khớp như vector phẳng trong BiLSTM, mô hình đồ thị sẽ khai thác trực tiếp cấu trúc xương giải phẫu và quan hệ không gian–thời gian giữa các khớp.
> 2. **Focal Loss kết hợp Hard Negative Mining và lấy mẫu cân bằng nguồn:** Tập trung phạt nặng các mẫu ADL khó hay bị nhận nhầm để giảm trực tiếp 1.513 FP và giảm độ lệch giữa SAFER với Kaggle, OCCU.
> 3. **Domain Generalization và chạy đa seed:** Bổ sung tăng cường góc quay, tốc độ khung hình và huấn luyện nhiều seed để nâng mạnh PR-AUC và Precision trên tập OOD — đặt mục tiêu thực tế đưa **Precision OOD lên trên 50%**.
> 4. **Diễn giải mô hình và tăng tốc biên:** Tích hợp trực quan hóa **Attention / SHAP** để giải thích rõ khớp nào gây lỗi, đồng thời xuất mô hình sang **ONNX / TensorRT** để tối ưu tốc độ chạy thời gian thực."

---

### Slide 10 — Kế hoạch Tuần 10–14 & Q&A (~45 giây)
**Lời thuyết trình:**
> "Về lộ trình cụ thể trong 5 tuần còn lại:
> - **Tuần 10–11:** Nhóm sẽ chạy bổ sung **Baseline Học máy**, chạy **đa seed** trên cùng bộ chia dữ liệu để có bảng so sánh đầy đủ, đồng thời huấn luyện thử nghiệm **ST-GCN / Transformer**.
> - **Tuần 12:** Áp dụng **Focal Loss, Hard Negative Mining và Domain Augmentation** tập trung cải thiện tập OOD.
> - **Tuần 13:** Triển khai giải thích mô hình bằng **Attention / SHAP**, tinh chỉnh Anti-ADL trên dữ liệu thực tế và chuyển đổi suy luận **ONNX**.
> - **Tuần 14:** Đánh giá tổng thể, hoàn thiện bản demo camera thời gian thực và viết báo cáo cuối kỳ.
>
> Phần trình bày của nhóm em đến đây là kết thúc. Em cảm ơn thầy và các bạn đã lắng nghe, rất mong nhận được câu hỏi và góp ý từ thầy cô ạ!"

---
---

# PHẦN 2: GIẢI THÍCH CHI TIẾT TOÀN BỘ FILE `.ipynb`

Tài liệu phân tích chi tiết file: **`fall_detection_v2_3datasets_colab_fixed (1).ipynb`** (11 cell code — Bước 1 đến Bước 11, chạy trên Google Colab GPU **Tesla T4**).

---

## 1. Tổng quan toàn bộ 11 Cell trong Notebook

| Cell | Bước trong Notebook | Nhiệm vụ chính | Đầu ra / Kết quả chính |
| :--- | :--- | :--- | :--- |
| **Cell 0** | Bước 1 | Cài thư viện, import PyTorch/Scikit-learn, cố định seed (`SEED=42`), kiểm tra GPU | `Device: cuda \| GPU: Tesla T4`; hằng số `SEQ_LEN=30`, `FRAME_STRIDE=2`, `RAW_DIM=52`, `FEATURE_DIM=108` |
| **Cell 1** | Bước 2 | Mount Google Drive, cấu hình đường dẫn 3 bộ dữ liệu và đường dẫn file cache `.npz` | Bật cả 3 nguồn `USE_KAGGLE`, `USE_SAFER`, `USE_OCCU`; định nghĩa `safer_pose.npz`, `occu_pose.npz` |
| **Cell 2** | Bước 3 | Tải bộ Kaggle `payutch/fall-video-dataset` bằng Kaggle API (bỏ qua nếu đã có) | Tìm thấy **6.988 file CSV** tại `/content/datasets/fall_video` |
| **Cell 3** | Bước 4 | Kiểm tra file cache `occu_pose.npz` trên Google Drive (đã trích pose sẵn ở máy local) | Xác nhận `OCCU: dùng cache có sẵn.` |
| **Cell 4** | Bước 5 | Định nghĩa các hàm cốt lõi: `normalize_frame` (52 chiều), `read_kpts_csv`, `pad_or_sample`, `safer_pkl_to_windows`, `build_features` (108 chiều) | Chuẩn bị toàn bộ pipeline biến đổi từ tọa độ khớp thô sang 108 đặc trưng |
| **Cell 5** | Bước 6 | Đọc 3 nguồn dữ liệu, sinh đặc trưng 108 chiều theo lô 10.000 mẫu và gộp bằng **Memory-Map (`X_all.npy`)** trên ổ cứng chống tràn RAM Colab | `X_all: (298140, 30, 108)`, `18.927 Fall`, `279.213 No_Fall`, `7.098 groups` |
| **Cell 6** | Bước 7 | Định nghĩa `FallDataset` (kèm 3 phép Augmentation), kiến trúc mạng `ImprovedBiLSTM`, hàm `predict`, `choose_threshold` (F2) và `metrics` (window + event level) | Kiến trúc mạng & bộ thước đo chuẩn |
| **Cell 7** | Bước 8 | Chia `Train+Val / Test` bằng `StratifiedGroupKFold(5)`, định nghĩa tính `mean/std` theo lô, `IndexedFallDataset` (đọc thẳng từ memmap) và vòng lặp huấn luyện `fit_model` | `Train+Val: 228.971 \| Test: 69.169 (4.262 Fall, 1.417 videos)` |
| **Cell 8** | Bước 9 | Chia tiếp `Train / Val` bằng `StratifiedGroupKFold(5)` bên trong `Train+Val`, huấn luyện mô hình & chọn ngưỡng tối ưu F2 trên Validation | Dừng sớm ở Epoch 19, **best epoch 11** (`val_PR_AUC = 0,8922`, `threshold = 0,4581`) |
| **Cell 9** | Bước 10 | Đánh giá trên **Test tổng**, tách riêng **3 nguồn** (Kaggle/OCCU/SAFER), đánh giá theo **3 mức che khuất** và đánh giá **OOD ngoài lab** (`SAFER Non-Lab Test`) | Toàn bộ số liệu bảng & biểu đồ trên Slide 6 và Slide 7 |
| **Cell 10** | Bước 11 | Đóng gói và lưu artifact **`fall_bilstm_v2.pt`** + **`test_metrics.json`** lên cả máy cục bộ, Google Drive và tải về máy | File `fall_bilstm_v2.pt` (1,74 MB) dùng trực tiếp trong `main.py` |

---

## 2. Dữ liệu đầu vào là gì? (Nguồn, định dạng và ý nghĩa)

Thay vì dùng ảnh/video RGB trực tiếp (nặng, dễ bị ảnh hưởng bởi màu quần áo, ánh sáng, phông nền), toàn bộ dữ liệu đầu vào của mô hình là **chuỗi tọa độ khung xương 2D gồm 17 khớp chuẩn COCO** theo thời gian. Mỗi khớp có 3 giá trị: `(x, y, confidence)`.

> **17 khớp chuẩn COCO (chỉ số 0 → 16):**
> `0`: mũi · `1–2`: mắt trái/phải · `3–4`: tai trái/phải · `5–6`: vai trái/phải · `7–8`: khuỷu tay trái/phải · `9–10`: cổ tay trái/phải · `11–12`: hông trái/phải · `13–14`: đầu gối trái/phải · `15–16`: cổ chân trái/phải.

Notebook gộp **3 bộ dữ liệu khác nhau**:

1. **Bộ Kaggle (`payutch/fall-video-dataset`):**
   - **Định dạng thô:** 6.988 file `.csv` (`3.848 No_Fall`, `3.140 Fall`), mỗi file chứa tọa độ `X, Y, Confidence` của 17 khớp theo từng `Frame`.
   - **Đặc điểm:** Mỗi file CSV là 1 đoạn clip ngắn → được chuyển thành đúng **1 cửa sổ** (loại bỏ 29 file rỗng/lỗi → còn **6.959 cửa sổ**, 6.959 nhóm video). Độ rõ khớp cao (`mean_vis = 0,945`), tỷ lệ nhãn khá cân bằng (`3.127 Fall` / `3.832 No_Fall`).

2. **Bộ SAFER-Activities (Normal + Wheelchair):**
   - **Định dạng thô:** 2 file pickle định dạng NTU:
     - `aic_normal_dataset_with_3d.pkl` (người đi lại bình thường)
     - `aic_wheelchair_dataset_with_3d.pkl` (người sử dụng xe lăn)
     - Ngoài ra có thêm 1 file riêng **`aic_normal_test_set_with_split_3d.pkl`** (30 video quay ngoài phòng lab) **không dùng để train**, chỉ dùng đánh giá OOD ở Bước 10.
   - **Cấu trúc trong `.pkl`:** Mỗi annotation chứa `keypoint` (tọa độ khớp), `keypoint_score` (độ tin cậy), `labels` (nhãn từng frame, trong đó **`9 = unstable`** và **`10 = fall`** được gộp thành lớp `Fall = 1`) và `frame_dir` (tên cảnh quay).
   - **Đặc điểm:** Video dài, đa góc camera → sau khi cắt cửa sổ trượt tạo ra **287.474 cửa sổ** (`15.401 Fall` / `272.073 No_Fall`), thuộc **79 nhóm cảnh** độc lập, độ rõ khớp cao (`mean_vis = 0,963`). Đã cache sẵn vào `safer_pose.npz` trên Drive để đỡ đọc lại `.pkl`.

3. **Bộ OCCU (Occlusion — Che khuất):**
   - **Định dạng thô:** Video gốc chứa nhiều tình huống người bị che khuất bởi đồ đạc/vật cản. Đã được chạy `yolo11n-pose.pt` trên máy cá nhân trước (bằng script `extract_occu.py`) để trích khung xương và lưu thành file nén **`occu_pose.npz`** (`X_raw`, `y`, `groups`, `visibility`) rồi upload lên Google Drive.
   - **Đặc điểm:** **3.707 cửa sổ** (`399 Fall` / `3.308 No_Fall`), **60 nhóm video**, tỷ lệ nhìn thấy khớp trung bình thấp (`mean_vis = 0,713`) → giúp mô hình học cách chịu đựng che khuất.

**Tổng hợp toàn bộ dữ liệu sau khi gộp:**
- Tổng số mẫu (cửa sổ): **`298.140`**
- Số mẫu Ngã (`Fall = 1`): **`18.927`** (~6,35%)
- Số mẫu Không ngã (`No_Fall = 0`): **`279.213`** (~93,65%) → tỷ lệ mất cân bằng **`1 : 14,75` (≈ 1 : 15)**
- Tổng số nhóm video độc lập: **`7.098`** (`6.959 + 60 + 79`)

---

## 3. Xử lý dữ liệu đầu vào như thế nào? (Chi tiết từng bước)

### Bước A — Chuẩn hóa từng khung hình: `normalize_frame(kpts)` (17×3 → 52 chiều thô)
Mỗi khung hình đầu vào có shape `(17, 3)` gồm `(x, y, conf)` được chuẩn hóa như sau:
1. **Lọc khớp hợp lệ:** Một khớp được coi là hợp lệ nếu `conf >= 0.20` và `x > 0, y > 0`. Nếu khung hình có **ít hơn 2 khớp hợp lệ** → trả về vector toàn `0` (coi như khung lỗi/mất người).
2. **Tìm khung bao khít (tight bounding box) của chính người đó:** Lấy `xmin, xmax, ymin, ymax` trên các khớp hợp lệ, tính chiều rộng $w = \max(x_{\max} - x_{\min}, 10^{-5})$ và chiều cao $h = \max(y_{\max} - y_{\min}, 10^{-5})$.
3. **Chuẩn hóa tọa độ về đoạn `[0, 1]`:**
   $$x_{\text{norm}} = \text{clip}\!\left(\frac{x - x_{\min}}{w}, 0, 1\right), \quad y_{\text{norm}} = \text{clip}\!\left(\frac{y - y_{\min}}{h}, 0, 1\right)$$
   - Khớp không hợp lệ bị gán tọa độ `(0, 0)` và `conf = 0`.
   - **Tác dụng:** Giúp mô hình **bất biến với vị trí đứng trong khung hình** (trái/phải/giữa) và **bất biến với khoảng cách xa/gần camera** (người to hay nhỏ đều được co về hộp `[0, 1] × [0, 1]`).
4. **Tính thêm chiều thứ 52 — Tỷ lệ khung bao (`aspect`):**
   $$\text{aspect} = \text{clip}\!\left(\frac{w}{h}, 0, 5\right)$$
   - Khi người đứng thẳng: $w < h \Rightarrow \text{aspect} \approx 0,3 - 0,5$.
   - Khi người ngã nằm ngang: $w > h \Rightarrow \text{aspect} > 1,0$.
   - Kết quả: 17 khớp × 3 giá trị (`x_norm, y_norm, conf`) = 51 chiều + 1 chiều `aspect` = **52 chiều (`RAW_DIM = 52`)**.

---

### Bước B — Giảm tần số khung hình & Cắt cửa sổ thời gian (`SEQ_LEN = 30`, `FRAME_STRIDE = 2`)
1. **Lấy mẫu bước nhảy (`FRAME_STRIDE = 2`):** Cứ 2 khung hình gốc lấy 1 khung (`[::2]`). Với video 30 FPS, tốc độ lấy mẫu là 15 bước/giây → 1 cửa sổ dài **30 bước** tương ứng đúng **2 giây chuyển động** — vừa đủ bao trọn toàn bộ diễn biến một cú ngã (đứng → mất thăng bằng → va chạm → nằm yên) mà giảm một nửa chi phí tính toán.
2. **Xử lý riêng cho từng nguồn:**
   - **Kaggle (`pad_or_sample`):** Nếu clip ngắn hơn 30 bước thì lặp lại khung cuối cho đủ 30; nếu dài hơn 30 bước thì lấy mẫu đều đúng 30 khung bằng `np.linspace(0, len-1, 30)`.
   - **SAFER (`safer_pkl_to_windows`):**
     - Nếu cảnh có nhiều người (`kp.ndim == 4`), chọn đúng người có điểm tin cậy khớp trung bình cao nhất (`argmax`).
     - **Chống rò rỉ đa góc camera:** Cắt bỏ hậu tố góc máy (`_d\d+`, `_Camera_\d+`, `_cam\d+`) khỏi tên file `frame_dir` để gom mọi góc máy của cùng 1 cảnh vào chung 1 `base_group` (`safer:<stem>`).
     - **Cắt cửa sổ trượt chồng lấn 50%:** Trượt cửa sổ dài `30` với bước nhảy `step = 15`. Bỏ qua các cửa sổ toàn 0 (đoạn video bị làm đen).
     - **Lọc nhãn mơ hồ ở rìa cú ngã (`MIN_FALL_FRAMES = 5`):** Đếm số bước có nhãn `{9, 10}` trong 30 bước:
       - `n_fall == 0` → gán nhãn **`0` (No_Fall)**.
       - `n_fall >= 5` → gán nhãn **`1` (Fall)**.
       - `1 <= n_fall <= 4` (cửa sổ chỉ mới chạm rìa đầu/cuối cú ngã) → **loại bỏ** để tránh làm nhiễu nhãn huấn luyện.

---

### Bước C — Kỹ thuật Đặc trưng 108 chiều: `build_features(raw)` (52 → 108 chiều)
Từ mỗi cửa sổ thô `(30, 52)`, hàm `build_features` tính ra chuỗi `(30, 108)` với 10 nhóm kênh:

| Chỉ số kênh | Số chiều | Tên đặc trưng | Cách tính & Ý nghĩa vật lý |
| :--- | :---: | :--- | :--- |
| `[0 : 34]` | **34** | `xy` | Tọa độ `(x, y)` đã chuẩn hóa của 17 khớp. |
| `[34 : 51]` | **17** | `conf` | Độ tin cậy YOLO Pose của 17 khớp (0 nếu bị ẩn/nhiễu). |
| `[51 : 68]` | **17** | `mask` | Mặt nạ nhị phân `1` nếu `conf >= 0.20`, ngược lại `0` — báo rõ cho mạng biết khớp nào đang bị che khuất. |
| `[68 : 69]` | **1** | `aspect` | Tỷ lệ `w / h` của khung bao người. |
| `[69 : 103]` | **34** | `velocity` | Đạo hàm bậc 1 theo thời gian `diff(xy)` (vận tốc dịch chuyển từng khớp giữa bước $t$ và $t-1$; bước đầu = 0). |
| `[103 : 104]` | **1** | `visible` | Tỷ lệ khớp nhìn thấy được trong khung (`mean(mask)` ∈ `[0, 1]`). |
| `[104 : 105]` | **1** | `mean_conf` | Độ tin cậy trung bình trên các khớp đang nhìn thấy. |
| `[105 : 106]` | **1** | `torso_angle` | Góc nghiêng thân người (radian, `0` = đứng thẳng, $\pi/2 \approx 1,57$ = nằm ngang): tính từ vector trung điểm hông `(11, 12)` đến trung điểm vai `(5, 6)`: $\theta = \arctan2(|(x_{\text{vai}} - x_{\text{hông}}) \cdot \text{aspect}|,\; y_{\text{hông}} - y_{\text{vai}}) \cdot \text{ok}$. Nhân thêm `aspect` để đưa trục $x$ về đúng tỷ lệ vật lý với trục $y$, đồng thời lấy trị tuyệt đối $|dx|$ giúp góc đối xứng khi lật ảnh. Nếu 1 trong 4 khớp vai/hông bị che (`ok = 0`) thì gán `0`. |
| `[106 : 107]` | **1** | `dangle` | Tốc độ thay đổi góc nghiêng thân `diff(torso_angle)` — rất lớn khi ngã đột ngột, rất nhỏ khi nằm chậm. |
| `[107 : 108]` | **1** | `daspect` | Tốc độ thay đổi tỷ lệ khung bao `diff(aspect)` — tăng vọt khi người đổ từ dọc sang ngang. |

> **Tổng cộng:** `34 + (17 + 17) + 34 + (1 + 1 + 1 + 1 + 1 + 1) = 108 chiều`.

---

### Bước D — Kỹ thuật chống tràn RAM trên Google Colab (Disk Cache + Memory-Map)
Mảng `X_all` có kích thước `298.140 × 30 × 108 × 4 bytes ≈ 3,86 GB`. Nếu nạp toàn bộ vào RAM rồi copy lúc gộp/chia tập, Colab miễn phí (12,7 GB RAM) sẽ bị crash ngay. Notebook giải quyết bằng 4 kỹ thuật:
1. Sinh đặc trưng cho SAFER và OCCU theo từng lô **10.000 mẫu** (`open_memmap`), ghi thẳng xuống đĩa (`/content/temp_chunks/`).
2. Gộp các file tạm thành duy nhất 1 file `X_all.npy` trên đĩa, xóa ngay file tạm và gọi `gc.collect()`.
3. Mở lại `X_all` ở chế độ đọc từ đĩa **`mmap_mode='r'`** (gần như tốn 0 MB RAM) và dùng `IndexedFallDataset` chỉ đọc đúng mẫu cần thiết của mỗi batch.
4. Tính `mean` và `std` chuẩn hóa theo từng lô 10.000 mẫu (`compute_mean_std_chunked`) thay vì tính một lần trên toàn bộ mảng.

---

## 4. Chia tập dữ liệu & Chống rò rỉ (Data Leakage Prevention)

1. **Phân tầng kép (Source × Label):** Tạo nhãn phân tầng `strat_target = source_ids * 2 + y_all` (6 tổ hợp = 3 nguồn × 2 lớp Fall/No_Fall) để đảm bảo tỷ lệ từng nguồn và từng lớp đều như nhau ở Train, Val và Test.
2. **Chia 2 cấp theo nhóm video (`StratifiedGroupKFold`, `n_splits=5`, `seed=42`):**
   - **Cấp ngoài (Outer):** Tách **80% Train+Val (`228.971` cửa sổ)** và **20% Test (`69.169` cửa sổ, `4.262 Fall`, `1.417` video độc lập)**.
   - **Cấp trong (Inner):** Chia tiếp trên `Train+Val` thành **Train (`tr`)** và **Validation (`va`)** cũng theo `groups`.
3. **Chuẩn hóa Z-score không rò rỉ:** Tính `mean` và `std` (cộng `1e-5` tránh chia 0) **duy nhất trên tập `tr`**, sau đó áp dụng `(x - mean) / std` cho cả Train, Val, Test và lưu cứng vào file `fall_bilstm_v2.pt` để lúc chạy real-time chuẩn hóa y hệt.

---

## 5. Tăng cường dữ liệu (Data Augmentation — chỉ bật khi Train)

Trong `FallDataset.__getitem__`, mỗi khi lấy 1 cửa sổ để huấn luyện (`train=True`), notebook áp dụng 3 phép tăng cường on-the-fly:
1. **Lật trái / phải đồng bộ 108 kênh (`p = 0,5`):**
   - Đảo tọa độ ngang $x \leftarrow 1 - x$ cho các khớp hợp lệ.
   - Hoán đổi các cặp khớp trái–phải theo mảng `LEFT_RIGHT` cho cả `xy`, `conf`, `mask`, và `velocity`.
   - Đảo dấu thành phần vận tốc ngang $v_x \leftarrow -v_x$.
   - *(Các kênh `aspect`, `torso_angle`, `dangle`, `daspect`, `visible`, `mean_conf` vốn đã thiết kế đối xứng nên không bị sai lệch khi lật!)*
2. **Giả lập che khuất động (`p = 0,5`):**
   - Chọn ngẫu nhiên một thời điểm `t0` ở nửa sau cửa sổ (từ bước 15 đến 26) và chọn ngẫu nhiên từ **1 đến 5 khớp** trong 17 khớp.
   - Xóa trắng các khớp đó từ `t0` đến hết cửa sổ (`xy=0`, `vel=0`, `conf=0`, `mask=0`) và cập nhật lại kênh `visible` (idx 103).
   - **Tác dụng:** Ép mô hình học cách vẫn nhận ra cú ngã ngay cả khi chân/hông/tay bị bàn ghế che mất lúc ngã xuống sàn.
3. **Nhiễu Gaussian nhẹ:** Cộng nhiễu $\mathcal{N}(0,\; 0.003)$ lên toàn bộ cửa sổ để tăng độ bền trước rung lắc tọa độ của YOLO Pose ngoài đời thực.

---

## 6. Kiến trúc mô hình `ImprovedBiLSTM` & Quá trình Huấn luyện

### Kiến trúc mạng (`432.034` tham số · `1,74 MB`)
```text
Input (B, 30, 108)
  │
  ▼ [1. Input Projection]
Linear(108 → 96) → LayerNorm(96) → GELU → Dropout(0.35)
  │  (B, 30, 96)
  ▼ [2. Temporal Encoder]
2-Layer Bidirectional LSTM (hidden=96, bidirectional=True, dropout=0.35)
  │  (B, 30, 192)   ← 96 chiều xuôi + 96 chiều ngược
  ▼ [3. Dual Pooling]
  ├── Nhánh A — Additive Tanh Attention: Linear(192→64) → Tanh → Linear(64→1) → Softmax → tổng có trọng số (B, 192)
  └── Nhánh B — Temporal Max-Pooling:    lấy cực đại theo trục thời gian (B, 192)
  │  Ghép 2 nhánh → (B, 384)
  ▼ [4. Classifier Head]
Linear(384 → 96) → LayerNorm(96) → GELU → Dropout(0.35) → Linear(96 → 1)
  │
  ▼
Logit (B,) → Sigmoid → Xác suất té ngã p ∈ [0, 1]
```

- **Vì sao dùng Dual Pooling (Attention + Max-Pooling)?**
  - **Attention** tập trung vào giai đoạn chuyển động quan trọng nhất của cú ngã (lúc mất thăng bằng và va chạm).
  - **Max-Pooling** giữ lại các xung đặc trưng đỉnh nhọn (vận tốc/góc nghiêng cực đại), giúp không bị "làm mờ" tín hiệu trong cửa sổ dài 30 bước.

### Cấu hình huấn luyện & Log thực tế
- **Hàm mất mát:** `BCEWithLogitsLoss(pos_weight = sqrt(neg / pos))`.
  - Vì dữ liệu mất cân bằng ~1:15, nếu dùng thẳng `pos_weight = 15` thì mô hình sẽ đoán quá nhiều báo giả (Precision sập mạnh). Dùng căn bậc hai $\sqrt{15} \approx 3,84$ giúp tăng mạnh Recall mà vẫn giữ Precision hợp lý.
- **Bộ tối ưu:** `AdamW(lr = 1e-3, weight_decay = 1e-3)`, cắt gradient `clip_grad_norm_(1.0)` chống bùng nổ gradient của LSTM.
- **Điều chỉnh tốc độ học & Dừng sớm:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` theo dõi `val_PR_AUC`; Early Stopping `patience = 8` (tối đa 60 epoch). Tự động lưu `checkpoint_best.pt` lên Drive mỗi khi `val_PR_AUC` cải thiện.
- **Diễn biến huấn luyện thực tế:**
  - Epoch 01: `loss = 0,2975`, `val_PR_AUC = 0,7895`
  - Epoch 07: `loss = 0,1510`, `val_PR_AUC = 0,8858`
  - **Epoch 11 (Best):** `loss = 0,1239`, **`val_PR_AUC = 0,8922`**
  - Epoch 12–19: `val_PR_AUC` dao động quanh `0,8817 – 0,8891` (không vượt kỷ lục suốt 8 epoch) → **Early Stopping dừng tại Epoch 19** và nạp lại trọng số tốt nhất ở **Epoch 11**.
- **Chọn ngưỡng quyết định (`choose_threshold`, $\beta = 2$):** Quét trên đường cong Precision–Recall của tập Validation để tối đa hóa **F2-score** (ưu tiên Recall hơn Precision vì bỏ sót người ngã nguy hiểm hơn báo nhầm) → thu được ngưỡng tối ưu **`threshold = 0,4581`**.

---

## 7. Tổng hợp toàn bộ Kết quả Đánh giá trong Notebook (Bước 9 & 10)

### 7.1. Validation vs. Test Nội bộ vs. SAFER OOD
| Tập đánh giá | PR-AUC | ROC-AUC | Recall | Precision | F1-Score | Event Recall | ADL Video FA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation** (`thr = 0,4581`) | 0,8922 | 0,9832 | 86,17% | 74,96% | 80,17% | 97,88% | 12,46% |
| **Test Tổng thể** (`69.169` cửa sổ) | **0,8875** | **0,9838** | **87,66%** | **71,18%** | **78,56%** | **97,70%** | **13,73%** |
| ↳ **Kaggle** (Test) | 0,9814 | 0,9846 | 97,62% | 85,99% | 91,44% | 97,62% | 13,16% |
| ↳ **OCCU** (Test — che khuất) | 0,9610 | 0,9957 | 95,06% | 67,54% | 78,97% | 100,0% | N/A *(không có video thuần ADL)* |
| ↳ **SAFER** (Test — trong lab) | 0,8637 | 0,9818 | 85,73% | 68,88% | 76,38% | 100,0% | 100,0% *(video rất dài, chưa qua Anti-ADL)* |
| **SAFER Non-Lab (OOD)** (`30` video ngoài lab) | **0,4594** | **0,9008** | **76,61%** | **23,45%** | **35,90%** | **100,0%** | 100,0% *(chưa qua Anti-ADL)* |

### 7.2. Ma trận nhầm lẫn trên Test Tổng thể (`69.169` cửa sổ)
- **TN (Đúng Không ngã):** `63.394` · **FP (Báo giả):** `1.513` → **FPR cấp cửa sổ** $= 1.513 / 64.907 = \mathbf{2,33\%}$
- **FN (Bỏ sót Ngã):** `526` · **TP (Đúng Ngã):** `3.736` → **Accuracy:** `97,05%`

### 7.3. Độ bền theo mức độ nhìn thấy khớp (Proxy che khuất trên Test)
- **Thấp (`vis < 0,35`):** `n = 781` → **Recall = `90,91%`**
- **Trung bình (`0,35 ≤ vis < 0,65`):** `n = 1.191` → **Recall = `91,38%`**
- **Cao (`vis ≥ 0,65`):** `n = 67.197` → **Recall = `87,59%`**

### 7.4. Artifact đầu ra (Bước 11)
File **`fall_bilstm_v2.pt`** lưu trọn gói toàn bộ thông tin cần để triển khai (`main.py`, `model.py`, `features.py`) khớp bit-for-bit với lúc huấn luyện: `state_dict`, `mean` (108), `std` (108), `threshold` (`0.458114`), `seq_len` (`30`), `frame_stride` (`2`), `raw_dim` (`52`), `feature_dim` (`108`), `pose_model` (`yolo11n-pose.pt`), `feature_schema`, `cfg`, và `test_metrics`.

---
---

# PHẦN 3: BỘ CÂU HỎI PHẢN BIỆN THƯỜNG GẶP (CHO CẢ 3 THÀNH VIÊN)

1. **Tại sao phải chia dữ liệu bằng `StratifiedGroupKFold` thay vì `train_test_split` thông thường?**
   > Vì 1 video cắt ra hàng chục đến hàng nghìn cửa sổ chồng lấn 50%. Nếu chia ngẫu nhiên theo cửa sổ, khung hình gần giống nhau của cùng 1 video sẽ rơi vào cả Train và Test gây **rò rỉ dữ liệu (data leakage)** làm điểm ảo cao. `StratifiedGroupKFold` ép toàn bộ cửa sổ cùng 1 cảnh (kể cả đa góc máy SAFER) nằm trọn trong 1 tập, đồng thời giữ đều tỷ lệ cả 3 nguồn và 2 nhãn.

2. **Tại sao dùng `pos_weight = sqrt(neg / pos)` thay vì `neg / pos`?**
   > Tỷ lệ `neg / pos` gần `15`. Nếu đặt `pos_weight = 15`, mô hình bị phạt quá nặng khi bỏ sót nên sẽ đoán "Ngã" tràn lan, làm Precision tụt rất sâu. Lấy căn bậc hai ($\approx 3,84$) là điểm cân bằng tốt giúp giữ Recall cao (87,66%) mà Precision vẫn đạt 71,18%.

3. **Tại sao chọn ngưỡng `0,4581` theo F2-score chứ không để mặc định `0,5` hay tối ưu F1?**
   > Trong bài toán y tế/an toàn, **bỏ sót người ngã (FN) nguy hiểm hơn báo nhầm (FP)**. Công thức F2 đặt trọng số cho Recall gấp 4 lần Precision nên ngưỡng hạ nhẹ xuống `0,4581` (chọn hoàn toàn trên tập Validation, không nhìn vào Test) để ưu tiên an toàn, sau đó phần báo giả sẽ được lọc tiếp bằng Anti-ADL.

4. **Tại sao trên tập SAFER Non-Lab (OOD) Precision chỉ còn `23,45%` nhưng Event Recall vẫn `100%`?**
   > Vì mô hình học được bản chất chuyển động ngã nên vẫn phát hiện trúng **100% cú ngã thật** ngoài lab (ROC-AUC vẫn 0,9008). Tuy nhiên do thay đổi bối cảnh ngoài lab (*domain shift*) và video hoạt động hàng ngày kéo dài có rất nhiều cửa sổ `No_Fall`, chỉ cần tỷ lệ báo giả cấp cửa sổ tăng nhẹ lên vài phần trăm là số FP đã lấn át TP khiến Precision cấp cửa sổ giảm mạnh xuống 23,45%. Đây chính là lý do cần bộ lọc Anti-ADL và các cải tiến ở tuần 10–14.

5. **Tại sao khi che khuất nặng (`vis < 0,35`), Recall (`90,91%`) lại cao hơn mức rõ nét (`vis ≥ 0,65`: `87,59%`)?**
   > Có 2 nguyên nhân: thứ nhất, nhóm đã áp dụng **augmentation giả lập che khuất** (xóa 1–5 khớp ở nửa sau cửa sổ) nên mô hình khá bền với mất khớp; thứ hai, cỡ mẫu nhóm che khuất nhỏ hơn rất nhiều (`n = 781` so với `67.197`) và chứa tỷ trọng cao các mẫu từ bộ OCCU vốn có động tác ngã rõ ràng hơn các chuỗi dài phức tạp của SAFER.

6. **Kết quả `5/5 đạt` của Anti-ADL có nghĩa là chạy lên tập OOD không còn báo giả nữa đúng không?**
   > Không ạ — nhóm đã ghi rõ trên Slide 8 đó là **Kiểm thử kịch bản tự động (Unit Test)** kiểm tra logic của 5 tình huống chuẩn (ngã nhanh, ngồi, cúi, nằm chậm, che khuất nặng và cooldown Telegram). Việc đánh giá định lượng Anti-ADL trực tiếp trên toàn bộ video OOD là một trong các đầu việc nhóm sẽ hoàn thiện trong giai đoạn Tuần 10–14.

7. **Tại sao khi tính góc nghiêng thân `torso_angle` lại phải nhân `aspect` vào `dx`?**
   > Vì ở bước `normalize_frame`, trục $x$ đã chia cho chiều rộng $w$ còn trục $y$ chia cho chiều cao $h$. Hai trục đang ở hai tỷ lệ khác nhau. Nhân `dx` với `aspect = w / h` sẽ khôi phục lại đúng tỷ lệ hình học thực giữa chiều ngang và chiều dọc của người, giúp tính góc nghiêng $\theta = \arctan2(|dx|, dy)$ chính xác.
