"""Fine-tune YOLO11 (pretrained COCO) cho bài toán phát hiện đeo khẩu trang 2 lớp.

Chạy:  python src/train.py [--model yolo11s.pt] [--epochs 100]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="yolo11s_mask")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data" / "yolo" / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=30,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        # Augmentation: ảnh gốc nhỏ, nhiều mặt nhỏ -> giữ mosaic, lật ngang, HSV, scale
        mosaic=1.0,
        close_mosaic=10,
        fliplr=0.5,
        scale=0.5,
        degrees=5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        workers=4,
        plots=True,
    )


if __name__ == "__main__":
    main()
