# BÁO CÁO THỰC HÀNH LAB 05
# PHÁT HIỆN ĐEO KHẨU TRANG TRONG ẢNH (MASK WEARING DETECTION)

**Môn học:** CS406 
**Dataset:** MaskFaceDataset 
**Mô hình:** YOLO11s (Ultralytics), fine-tune từ trọng số tiền huấn luyện COCO 
**Sinh viên thực hiện:** ……………………… — MSSV: ………………

---

## 1. Giới thiệu bài toán

Trong dịch tễ học, đeo khẩu trang nơi công cộng là một biện pháp phòng lây nhiễm hô hấp hiệu quả, nhưng việc giám sát thủ công ở bệnh viện, nhà ga hay trường học tốn nhiều nhân lực. Bài toán **phát hiện đeo khẩu trang** (mask wearing detection) cần một hệ thống thị giác máy tính tự động trả lời hai câu hỏi cho mỗi bức ảnh:

1. **Ở đâu** có khuôn mặt người? → định vị bằng *bounding box*.
2. Mỗi khuôn mặt **có đeo khẩu trang đúng cách hay không**? → phân loại.

Vì cần cả định vị lẫn phân loại nhiều đối tượng trong cùng một ảnh, đây là bài toán **Object Detection** chứ không phải Image Classification. Mỗi ảnh có thể chứa từ 1 đến hơn 100 khuôn mặt.

**Đầu vào:** một ảnh RGB bất kỳ. 
**Đầu ra:** danh sách các bộ `(x1, y1, x2, y2, lớp, độ tin cậy)` với 2 lớp:

| Lớp | Ý nghĩa |
|---|---|
| `with_mask` | Đeo khẩu trang **đúng** (che kín mũi và miệng) |
| `without_mask` | **Không** đeo khẩu trang, hoặc đeo sai (kéo xuống cằm, hở mũi) |

**Thách thức chính:** khuôn mặt rất nhỏ trong ảnh đám đông, che khuất lẫn nhau, đa dạng góc nhìn và kiểu khẩu trang (y tế, vải, N95, màu đen), và dữ liệu mất cân bằng mạnh giữa hai lớp.

---

## 2. Mô tả dataset

### 2.1. Tổng quan

MaskFaceDataset gồm **853 ảnh PNG**, mỗi ảnh có một file nhãn **Pascal VOC (XML)** cùng tên. Mỗi đối tượng được gán nhãn bằng tên lớp và bbox `(xmin, ymin, xmax, ymax)` theo pixel.

| Thuộc tính | Giá trị |
|---|---|
| Số ảnh | 853 |
| Tổng số bbox (khuôn mặt) | 4.072 |
| Số mặt / ảnh | trung bình 4,8; tối đa 115 |
| Kích thước ảnh phổ biến | 301×400, 400×267, 400×225 (ảnh nhỏ, cạnh dài ≈ 400 px) |
| Cạnh bbox (√diện tích), trung vị | **23 px** |
| Tỉ lệ bbox có cạnh < 16 px | 28,3 % |
| Tỉ lệ bbox có cạnh < 32 px | 68,1 % |

Dữ liệu gốc có **3 nhãn**: `with_mask` (3.232), `without_mask` (717), `mask_weared_incorrect` (123).

### 2.2. Gộp về 2 lớp

Đề bài yêu cầu 2 lớp, trong đó `with_mask` là **đeo đúng**. Vì vậy nhãn `mask_weared_incorrect` (đeo sai: hở mũi, kéo xuống cằm) được **gộp vào `without_mask`**: về mặt phòng dịch, người đeo sai cũng không được bảo vệ, nên một hệ thống giám sát cần cảnh báo họ. Lựa chọn này còn giúp lớp thiểu số có thêm 123 mẫu.

| Lớp sau khi gộp | Số bbox | Tỉ lệ |
|---|---|---|
| `with_mask` | 3.232 | 79,4 % |
| `without_mask` (gồm cả đeo sai) | 840 | 20,6 % |

### 2.3. Chia tập

Dữ liệu được chia theo ảnh với tỉ lệ **70 / 15 / 15** (seed = 42). Để tỉ lệ lớp thiểu số ở 3 tập tương đương nhau, ảnh được chia theo hai nhóm (có / không chứa ít nhất một mặt `without_mask`) rồi mới trộn lại (phân tầng thô).

| Tập | Số ảnh | `with_mask` | `without_mask` |
|---|---|---|---|
| Train | 597 | 2.233 | 570 |
| Validation | 128 | 581 | 120 |
| Test | 128 | 418 | 150 |

![Thống kê dataset](figures/dataset_stats.png)
*Hình 1. Trái: phân bố nhãn gốc. Giữa: phân bố sau khi gộp, theo tập. Phải: phân bố kích thước bbox; đa số mặt chiếm dưới 10 % cạnh ảnh.*

![Ảnh mẫu](figures/dataset_samples.png)
*Hình 2. Ảnh mẫu với nhãn gốc. Có thể thấy dataset có cả ảnh cận mặt lẫn ảnh đám đông với mặt rất nhỏ. Một số khuôn mặt không được gán nhãn (ví dụ người phía sau quầy ở ảnh 769, người đi bộ ở ảnh 418).*

### 2.4. Nhận xét về dữ liệu

- **Mất cân bằng lớp** khoảng 4:1, nghiêng về `with_mask`.
- **Đối tượng nhỏ chiếm đa số**: gần 70 % khuôn mặt có cạnh dưới 32 px trên ảnh gốc khoảng 400 px. Đây là lý do chọn kích thước đầu vào 640 (phóng to ảnh khoảng 1,6 lần).
- **Nhãn chưa đầy đủ / có nhiễu**: nhiều mặt nhỏ ở hậu cảnh không được gán nhãn, và một vài mặt đeo hở mũi vẫn mang nhãn `with_mask`. Điều này ảnh hưởng trực tiếp đến cách đọc chỉ số (mục 5.4).

### 2.5. Tiền xử lý

Script [`src/prepare_data.py`](../src/prepare_data.py) chuyển mỗi bbox VOC sang định dạng YOLO `class x_center y_center width height` (chuẩn hoá về [0, 1]), cắt bbox vượt biên ảnh và sinh file `data.yaml`.

---

## 3. Kiến trúc mô hình

### 3.1. Lý do chọn YOLO11

| Tiêu chí | Lựa chọn |
|---|---|
| Họ mô hình | **One-stage detector** (YOLO): nhanh, phù hợp cả ứng dụng thời gian thực (camera) |
| Phiên bản | **YOLO11s** (Ultralytics 8.4): 9,4 triệu tham số, 21,7 GFLOPs |
| Khởi tạo | Trọng số **tiền huấn luyện trên COCO**: dataset chỉ có 597 ảnh train, nên transfer learning là cần thiết |

So với detector hai giai đoạn (Faster R-CNN), YOLO nhanh hơn nhiều lần ở độ chính xác tương đương trên bài toán ít lớp. Bản `s` (small) cân bằng giữa tốc độ và khả năng bắt mặt nhỏ. Bản `n` (nano) thường kém hơn rõ rệt với đối tượng nhỏ.

### 3.2. Cấu trúc

```mermaid
flowchart LR
    A["Ảnh 640×640×3"] --> B["Backbone<br/>Conv + C3k2<br/>SPPF + C2PSA"]
    B -->|P3 stride 8| N["Neck<br/>FPN + PAN<br/>(C3k2)"]
    B -->|P4 stride 16| N
    B -->|P5 stride 32| N
    N -->|80×80| H1["Head P3<br/>mặt nhỏ"]
    N -->|40×40| H2["Head P4<br/>mặt vừa"]
    N -->|20×20| H3["Head P5<br/>mặt lớn"]
    H1 & H2 & H3 --> O["NMS →<br/>bbox + lớp + conf"]
```

- **Backbone**: các khối Conv và **C3k2** (biến thể CSP với kernel nhỏ, nhẹ hơn C2f của YOLOv8) trích xuất đặc trưng đa mức. **SPPF** (Spatial Pyramid Pooling – Fast) mở rộng trường tiếp nhận. **C2PSA** (Partial Self-Attention) giúp mô hình chú ý vào vùng quan trọng như vùng mũi–miệng.
- **Neck (FPN + PAN)**: kết hợp đặc trưng ngữ nghĩa sâu (top-down) với đặc trưng chi tiết nông (bottom-up), rất quan trọng khi phát hiện mặt nhỏ.
- **Head**: *decoupled* (tách nhánh phân loại và hồi quy bbox) và **anchor-free**, dự đoán trên 3 tỉ lệ (stride 8/16/32). Nhánh P3 (lưới 80×80) chịu trách nhiệm cho các mặt nhỏ, vốn chiếm đa số trong dataset.
- **Hàm mất mát**: `box_loss` (CIoU) + `dfl_loss` (Distribution Focal Loss, tinh chỉnh biên bbox) + `cls_loss` (BCE). Gán nhãn mẫu dương bằng **Task-Aligned Assigner**.
- Lớp đầu ra được thay từ 80 lớp COCO sang **2 lớp**. 493/499 tensor trọng số được kế thừa; chỉ phần phân loại của head được khởi tạo lại.

---

## 4. Quy trình huấn luyện

```mermaid
flowchart LR
    A[VOC XML<br/>3 lớp] -->|prepare_data.py| B[YOLO txt<br/>2 lớp<br/>70/15/15]
    B -->|train.py| C[YOLO11s<br/>fine-tune<br/>100 epoch]
    C --> D[best.pt<br/>theo fitness trên val]
    D -->|evaluate.py| E[Đánh giá test<br/>+ phân tích lỗi]
    D -->|predict.py / app.py| F[Ảnh mới<br/>& ứng dụng web]
```

### 4.1. Cấu hình

| Siêu tham số | Giá trị | Ghi chú |
|---|---|---|
| Kích thước ảnh | 640 | phóng to ảnh gốc khoảng 400 px để mặt nhỏ rõ hơn |
| Epochs / patience | 100 / 30 | early stopping không kích hoạt |
| Batch size | 16 | |
| Optimizer | AdamW, lr0 = 0,001, weight decay 5e-4 | |
| Lịch học | Cosine, warmup 3 epoch | |
| Mixed precision | AMP (FP16) | |
| Seed | 42, deterministic | tái lập được |

### 4.2. Tăng cường dữ liệu (augmentation)

| Kỹ thuật | Tham số | Mục đích |
|---|---|---|
| Mosaic | p = 1,0; tắt ở 10 epoch cuối | ghép 4 ảnh, tạo nhiều mặt nhỏ và ngữ cảnh đa dạng |
| Lật ngang | p = 0,5 | khuôn mặt đối xứng trái–phải |
| Scale / Translate | ±50 % / ±10 % | đa dạng kích thước mặt |
| Xoay | ±5° | nghiêng đầu nhẹ |
| HSV | h 0,015, s 0,7, v 0,4 | đa dạng màu khẩu trang và ánh sáng |
| Random erasing | 0,4 | mô phỏng che khuất |

Không dùng lật dọc vì mặt người không bao giờ lộn ngược trong bối cảnh thực tế.

### 4.3. Diễn biến huấn luyện

- Phần cứng: **NVIDIA RTX 5050 Laptop (8 GB)**, PyTorch 2.11 + CUDA 12.8.
- Thời gian: 100 epoch trong **khoảng 20 phút** (khoảng 12 giây/epoch).
- **Mô hình tốt nhất ở epoch 76** (fitness = 0,1·mAP50 + 0,9·mAP50-95 trên val).

![Đường cong huấn luyện](figures/train_curves.png)
*Hình 3. Loss và chỉ số trên tập validation theo epoch.*

Nhận xét:
- Loss train giảm đều. Loss val giảm nhanh trong 20 epoch đầu rồi đi ngang từ khoảng epoch 50, không tăng trở lại, nên **không có dấu hiệu overfitting rõ rệt**.
- mAP50 đạt khoảng 0,85 chỉ sau 10 epoch nhờ trọng số COCO. Phần còn lại chủ yếu cải thiện độ chính xác định vị (mAP50-95 tăng từ 0,51 lên 0,59).
- Precision (khoảng 0,93) luôn cao hơn recall (khoảng 0,85): mô hình "thận trọng", lỗi chủ yếu là **bỏ sót** chứ không phải báo nhầm.

---

## 5. Kết quả đánh giá

### 5.1. Chỉ số tổng hợp

Đánh giá bằng `best.pt` theo chuẩn COCO (P/R tại ngưỡng tối ưu F1; mAP50 = AP tại IoU 0,5; mAP50-95 = trung bình AP trên IoU 0,5:0,95).

| Tập | Precision | Recall | **mAP50** | **mAP50-95** |
|---|---|---|---|---|
| Validation (128 ảnh, 701 mặt) | 0,940 | 0,841 | 0,918 | 0,591 |
| **Test** (128 ảnh, 568 mặt) | **0,957** | **0,880** | **0,935** | **0,657** |

### 5.2. Theo từng lớp (tập test)

| Lớp | Số mặt | Precision | Recall | AP50 | AP50-95 |
|---|---|---|---|---|---|
| `with_mask` | 418 | 0,954 | 0,914 | **0,956** | 0,705 |
| `without_mask` | 150 | 0,960 | 0,847 | **0,914** | 0,609 |

- `with_mask` tốt hơn `without_mask` khoảng 4 điểm AP50. Nguyên nhân là lớp này có gấp 4 lần dữ liệu và đặc trưng thị giác rõ ràng (một mảng màu đồng nhất che nửa dưới mặt).
- `without_mask` có precision cao nhưng recall thấp hơn: mô hình bỏ sót mặt không đeo khẩu trang nhiều hơn. Mặt không đeo khẩu trang ở xa trông giống "một khuôn mặt bình thường" và dễ lẫn vào nền.
- **Tốc độ suy luận:** khoảng 6–10 ms/ảnh trên GPU (≥ 100 FPS), đủ cho ứng dụng thời gian thực.

> Test cao hơn validation khoảng 2 điểm mAP50 không có nghĩa là mô hình "tốt hơn trên test". Với chỉ 128 ảnh mỗi tập, chênh lệch này nằm trong biên dao động do cách chia. Ngoài ra, tập val có hai ảnh đám đông rất dày (83 và 51 mặt, phần lớn là mặt nhỏ), kéo recall xuống.

### 5.3. Ma trận nhầm lẫn

![Confusion matrix](figures/test_confusion_matrix_normalized.png)
*Hình 4. Ma trận nhầm lẫn chuẩn hoá theo cột (cột = nhãn thật) trên tập test.*

- **Nhầm giữa hai lớp rất ít**: 2 % `without_mask` bị đoán thành `with_mask`, 1 % ngược lại. Khi mô hình đã tìm thấy mặt, nó gần như luôn phân loại đúng.
- Khoảng 3 % mặt mỗi lớp bị **bỏ sót hoàn toàn** (hàng *background*).
- Cột *background* cho thấy phần lớn các dự đoán "thừa" (không khớp nhãn nào) mang nhãn `with_mask` (61 %). Mục 5.4 phân tích phần lớn trong số này thực ra là **mặt thật không được gán nhãn**.

Đường Precision–Recall và F1 theo ngưỡng: [figures/test_BoxPR_curve.png](figures/test_BoxPR_curve.png), [figures/test_BoxF1_curve.png](figures/test_BoxF1_curve.png).

### 5.4. Phân tích lỗi

Ghép dự đoán (conf ≥ 0,25) với nhãn thật theo IoU ≥ 0,5 trên tập test:

| Kích thước mặt (cạnh) | Số mặt | Phát hiện đúng | **Recall** |
|---|---|---|---|
| Nhỏ (< 16 px) | 137 | 111 | **81,0 %** |
| Vừa (16–32 px) | 236 | 225 | 95,3 % |
| Lớn (> 32 px) | 195 | 188 | 96,4 % |

| Loại lỗi | Số lượng |
|---|---|
| Định vị đúng nhưng sai lớp | 5 |
| Dự đoán không khớp nhãn nào ("FP") | 58 |

**Kết luận:**
1. **Kích thước là yếu tố quyết định.** Recall giảm khoảng 15 điểm với mặt dưới 16 px. Ở kích thước này, mặt chỉ còn vài chục pixel và vùng khẩu trang chỉ vài pixel.
2. **Phân loại gần như đã giải quyết xong** (chỉ 5 lỗi sai lớp trên 568 mặt). Điểm nghẽn là khâu *định vị* mặt nhỏ.
3. **Nhiều "FP" thực ra là nhãn thiếu.** Hình 6 cho thấy ở các ảnh đám đông, mô hình phát hiện thêm những khuôn mặt nhỏ, mờ ở hậu cảnh mà người gán nhãn bỏ qua. Vì vậy precision thực tế của mô hình **cao hơn** con số báo cáo.

---

## 6. Hình minh hoạ dự đoán

### 6.1. Trên tập test

![GT vs Pred](figures/test_gt_vs_pred.png)
*Hình 5. Trái: nhãn thật. Phải: dự đoán (xanh = with_mask, cam = without_mask, kèm độ tin cậy). Mô hình phát hiện đúng cả khẩu trang trắng, xanh, đen, xám và mặt không đeo khẩu trang (ảnh 182).*

Ở ảnh 60, khẩu trang để **hở mũi** nhưng nhãn gốc là `with_mask` và mô hình cũng học theo. Đây là ví dụ cho nhiễu nhãn của dataset.

![Ca lỗi](figures/test_failure_cases.png)
*Hình 6. Ba ảnh test có nhiều lỗi nhất, đều là ảnh đám đông. Ảnh 240 (61 mặt): mô hình bỏ sót vài mặt rất nhỏ ở mép và đoán nhầm vài mặt nghiêng. Ảnh 706 và 255: mô hình dự đoán **nhiều hơn** nhãn thật (24 so với 17 và 19), và phần lớn các box "thừa" là mặt đeo khẩu trang thật ở hậu cảnh không được gán nhãn.*

### 6.2. Trên ảnh mới (ngoài dataset)

Để kiểm tra khả năng tổng quát hoá, mô hình được thử trên 7 ảnh tải từ Wikimedia Commons (giấy phép tự do, xem `samples/CREDITS.md`). Các ảnh này có độ phân giải cao hơn (1280 px), bối cảnh và góc chụp khác hẳn dữ liệu huấn luyện.

![Ảnh mới](figures/new_images_pred.png)
*Hình 7. Dự đoán trên ảnh mới (conf ≥ 0,35).*

| Ảnh | Kết quả | Đánh giá |
|---|---|---|
| 01 – hai thiếu niên | 1 with_mask, 1 without_mask | ✅ Đúng. Đáng chú ý: người bên phải **kéo khẩu trang xuống cằm** và được xếp `without_mask`, đúng với định nghĩa đã gộp nhãn "đeo sai". |
| 02 – Copenhagen | 2 with_mask | ✅ Đúng, kể cả khẩu trang đen và đỏ sẫm |
| 03 – đám đông Shibuya | 14 with_mask, 8 without_mask | ⚠️ Phát hiện được nhiều mặt nhỏ, nhưng bỏ sót một số mặt ở xa, và một vài box khó kiểm chứng bằng mắt |
| 04 – khẩu trang N95 + kính râm | 1 with_mask (0,71) | ✅ Đúng, dù kiểu khẩu trang N95 hiếm trong dữ liệu train nên độ tin cậy thấp hơn |
| 05 – du khách Bruges | 1 with_mask | ✅ Đúng (mặt nhỏ, đội mũ). Người phía sau bị che khuất không được phát hiện. |
| 06 – đám đông không đeo khẩu trang | 2 with_mask, 4 without_mask | ⚠️ Người đeo **mặt nạ trùm đầu** (balaclava) bị xếp `with_mask` (0,81). Đây là một dạng che mặt mô hình chưa từng thấy. Nhiều mặt bị che bởi gối không được phát hiện. |
| 07 – tượng đeo khẩu trang | 2 with_mask | ⚠️ "Đúng" về thị giác, nhưng đây là **tượng**, không phải người thật. Mô hình không phân biệt được người thật với tượng hay ảnh in. |

---

## 7. Nhận xét & hạn chế

**Điểm mạnh**
- Đạt **mAP50 = 0,935** và **mAP50-95 = 0,657** trên test với chỉ 597 ảnh train, nhờ transfer learning từ COCO.
- Phân loại hai lớp gần như hoàn hảo khi đã định vị được mặt (chỉ khoảng 1–2 % nhầm lớp).
- Nhanh (khoảng 100+ FPS trên GPU laptop), nhẹ (19 MB), tổng quát hoá khá tốt sang ảnh ngoài dataset với khẩu trang nhiều màu và kiểu dáng.

**Hạn chế**
1. **Mặt nhỏ** (< 16 px): recall chỉ khoảng 81 %, là nguồn lỗi lớn nhất.
2. **Mất cân bằng lớp** (4:1): lớp `without_mask` có recall thấp hơn `with_mask` khoảng 7 điểm. Trong ứng dụng giám sát, đây lại chính là lớp quan trọng cần bắt.
3. **Chất lượng nhãn**: nhãn thiếu ở hậu cảnh làm sai lệch precision, và một số mặt đeo hở mũi lại mang nhãn `with_mask`. Mô hình học theo nên chưa phân biệt tốt "đeo đúng" và "đeo sai".
4. **Gộp lớp `mask_weared_incorrect`** chỉ có 123 mẫu, nên khả năng nhận diện "đeo sai" chủ yếu đến từ các ca rõ ràng (kéo hẳn xuống cằm). Các ca tinh tế (hở mũi) chưa đáng tin.
5. **Không phân biệt "che mặt" với "khẩu trang y tế"**: balaclava, khăn quàng hay tay che miệng có thể bị xếp `with_mask`. Mô hình cũng phát hiện trên tượng hoặc ảnh in.
6. **Tập test nhỏ** (128 ảnh) nên chỉ số có phương sai lớn. Cần cross-validation để kết luận chắc chắn hơn.
7. **Lệch miền**: ảnh train chủ yếu là ảnh báo chí độ phân giải thấp (khoảng 400 px), khác với camera giám sát thực tế (góc cao, hồng ngoại ban đêm).

---

## 8. Đề xuất cải thiện

| Hướng | Cách làm cụ thể | Giải quyết hạn chế |
|---|---|---|
| Tăng độ phân giải đầu vào | Huấn luyện / suy luận ở `imgsz=960–1280`, hoặc **SAHI** (cắt ảnh thành ô, dự đoán từng ô rồi ghép lại) | Mặt nhỏ (1) |
| Thêm đầu dự đoán P2 | Dùng cấu hình `yolo11-p2.yaml` (stride 4) | Mặt nhỏ (1) |
| Cân bằng lớp | Oversample ảnh chứa `without_mask`; tăng trọng số `cls` loss; copy-paste augmentation cho mặt không khẩu trang | Mất cân bằng (2) |
| Làm sạch nhãn | Dùng chính mô hình để gợi ý mặt bị thiếu nhãn (pseudo-label), người kiểm duyệt lại; sửa ca hở mũi | Nhãn (3) |
| Bổ sung dữ liệu | Kết hợp dataset công khai khác (MAFA, Face Mask Detection 12k, MaskedFace-Net cho ca đeo sai) | (4), (5), (7) |
| Pipeline 2 giai đoạn | Face detector chuyên dụng (RetinaFace / SCRFD) + bộ phân loại 3 lớp (đúng / sai / không) trên crop mặt | (1), (4) |
| Chọn ngưỡng theo ứng dụng | Hạ conf cho lớp `without_mask` để ưu tiên recall (giám sát), hoặc dùng ngưỡng tối ưu F1 từ đường F1 | (2) |
| Đánh giá vững hơn | K-fold cross-validation (k = 5), báo cáo trung bình ± độ lệch chuẩn | (6) |
| Mô hình lớn hơn / ensemble | YOLO11m/l, TTA (test-time augmentation), Weighted Boxes Fusion | chung |
| Triển khai | Export ONNX / TensorRT, chạy realtime với video, thêm tracking (ByteTrack) để đếm người không đeo khẩu trang theo thời gian | ứng dụng |

---

## 9. Ứng dụng prototype (nâng cao)

Ứng dụng web [`app.py`](../app.py), viết bằng **Gradio**, cho phép:
- **Upload ảnh** (kéo–thả hoặc chọn file) hoặc chọn ảnh ví dụ có sẵn trong `samples/`;
- **Điều chỉnh ngưỡng confidence** bằng thanh trượt;
- Xem ảnh kết quả có bbox màu (xanh = đeo, cam = không đeo / đeo sai), **số lượng mỗi lớp** và **tỉ lệ tuân thủ**.

Ví dụ với ảnh `01_teens_madison.jpg`, ứng dụng trả về: *"Phát hiện 2 khuôn mặt — Đeo khẩu trang: 1 — Không đeo / đeo sai: 1 — Tỉ lệ tuân thủ: 50 %"*.

Cách chạy:
```bash
.venv/Scripts/python app.py
# mở http://127.0.0.1:7860
```

<!-- Chèn ảnh chụp màn hình giao diện ứng dụng tại đây: ![Giao diện](figures/app_screenshot.png) -->

---

## 10. Kết luận

Bài thực hành đã xây dựng một mô hình phát hiện đeo khẩu trang hoàn chỉnh, từ khâu chuyển đổi dữ liệu, huấn luyện YOLO11s, đánh giá và phân tích lỗi đến ứng dụng web. Mô hình đạt **mAP50 = 0,935** trên tập test và chạy thời gian thực. Phân tích cho thấy nút thắt hiện nay **không nằm ở phân loại** (gần như không nhầm lớp) mà nằm ở **phát hiện mặt nhỏ** và **chất lượng, độ cân bằng của dữ liệu**. Đây là các hướng ưu tiên để cải thiện tiếp theo.

---

## Phụ lục: Tái lập kết quả

| File | Chức năng |
|---|---|
| `src/prepare_data.py` | VOC → YOLO, gộp lớp, chia tập, vẽ Hình 1–2 |
| `src/train.py` | Huấn luyện YOLO11s |
| `src/evaluate.py` | Đánh giá val/test, phân tích lỗi, vẽ Hình 4–6, ghi `docs/metrics.json` |
| `src/predict.py` | Dự đoán ảnh mới, vẽ Hình 7 |
| `app.py` | Ứng dụng web Gradio |
| `runs/yolo11s_mask/weights/best.pt` | Trọng số mô hình tốt nhất |

Môi trường: Python 3.11, PyTorch 2.11 + CUDA 12.8, Ultralytics 8.4.238, Gradio.
