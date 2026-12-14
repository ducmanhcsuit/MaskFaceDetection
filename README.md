# Lab05 — Phát hiện đeo khẩu trang (Mask Wearing Detection)

YOLO11s fine-tune trên MaskFaceDataset, 2 lớp: `with_mask` / `without_mask`.

## Cấu trúc

```
MaskFaceDataset/        dữ liệu gốc (853 ảnh PNG + 853 XML Pascal VOC)
src/prepare_data.py     VOC -> YOLO, gộp 3 lớp về 2 lớp, chia train/val/test 70/15/15, vẽ thống kê
src/train.py            fine-tune YOLO11s (pretrained COCO)
src/evaluate.py         đánh giá val/test, phân tích lỗi, vẽ hình GT vs Pred
src/predict.py          dò tìm trên ảnh mới (thư mục hoặc 1 ảnh)
app.py                  ứng dụng web Gradio: upload ảnh -> kết quả
samples/                ảnh mới ngoài dataset (Wikimedia Commons, xem CREDITS.md)
docs/BaoCao.md          báo cáo
docs/figures/           hình dùng trong báo cáo
runs/yolo11s_mask/      log huấn luyện + weights/best.pt
```

## Chạy lại từ đầu

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install ultralytics gradio pandas

.venv/Scripts/python src/prepare_data.py
.venv/Scripts/python src/train.py              # ~100 epoch
.venv/Scripts/python src/evaluate.py
.venv/Scripts/python src/predict.py samples/
.venv/Scripts/python app.py                    # mở http://127.0.0.1:7860
```
