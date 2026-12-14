"""Dò tìm khẩu trang trên ảnh mới (ngoài dataset).

Chạy:  python src/predict.py samples/            (cả thư mục)
       python src/predict.py path/to/img.jpg
Kết quả: outputs/<tên ảnh> (ảnh đã vẽ bbox) + docs/figures/new_images_pred.png (lưới tổng hợp).
"""
import argparse
import math
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_W = ROOT / "runs" / "yolo11s_mask" / "weights" / "best.pt"
COL = {0: (143, 157, 42), 1: (81, 111, 231)}
NAMES = ["with_mask", "without_mask"]


def annotate(model, img_bgr, conf=0.35, imgsz=640):
    r = model.predict(img_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    out = img_bgr.copy()
    counts = [0, 0]
    t = max(1, round(min(out.shape[:2]) / 300))
    for c, (x1, y1, x2, y2), s in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
        c = int(c)
        counts[c] += 1
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), COL[c], t + 1)
        label = f"{NAMES[c]} {s:.2f}"
        fs = 0.4 * t
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        cv2.rectangle(out, (int(x1), int(y1) - th - 4), (int(x1) + tw, int(y1)), COL[c], -1)
        cv2.putText(out, label, (int(x1), int(y1) - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t)
    return out, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--weights", default=str(DEFAULT_W))
    ap.add_argument("--conf", type=float, default=0.35)
    args = ap.parse_args()

    src = Path(args.source)
    files = sorted(p for p in (src.iterdir() if src.is_dir() else [src])
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    model = YOLO(args.weights)
    (ROOT / "outputs").mkdir(exist_ok=True)
    results = []
    for p in files:
        img = cv2.imread(str(p))
        out, counts = annotate(model, img, args.conf)
        cv2.imwrite(str(ROOT / "outputs" / p.name), out)
        results.append((p.name, out, counts))
        print(f"{p.name}: with_mask={counts[0]}  without_mask={counts[1]}")

    if results:
        cols = min(3, len(results))
        rows = math.ceil(len(results) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
        for a in axes.ravel():
            a.axis("off")
        for a, (name, out, c) in zip(axes.ravel(), results):
            a.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
            a.set_title(f"{name}\nwith_mask={c[0]}, without_mask={c[1]}", fontsize=9)
        fig.tight_layout()
        (ROOT / "docs" / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / "docs" / "figures" / "new_images_pred.png", dpi=110)


if __name__ == "__main__":
    main()
