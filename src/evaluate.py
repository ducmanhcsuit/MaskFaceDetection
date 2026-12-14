"""Đánh giá mô hình trên tập test + vẽ hình minh hoạ dự đoán (GT vs Pred).

Chạy:  python src/evaluate.py [--weights runs/yolo11s_mask/weights/best.pt]
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yolo"
FIG = ROOT / "docs" / "figures"
NAMES = ["with_mask", "without_mask"]
COL = {0: (143, 157, 42), 1: (81, 111, 231)}  # BGR: xanh / cam


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def load_gt(img_path: Path, w, h):
    lbl = DATA / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    out = []
    for line in lbl.read_text().splitlines():
        c, xc, yc, bw, bh = map(float, line.split())
        out.append((int(c), (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
    return out


def draw(img, boxes, with_conf=False):
    img = img.copy()
    for b in boxes:
        c, x1, y1, x2, y2 = b[:5]
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COL[c], 2)
        if with_conf:
            cv2.putText(img, f"{b[5]:.2f}", (int(x1), max(10, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL[c], 1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "yolo11s_mask" / "weights" / "best.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    model = YOLO(args.weights)
    FIG.mkdir(parents=True, exist_ok=True)

    # 1) Chỉ số chuẩn COCO-style trên test
    res = {}
    for split in ("val", "test"):
        m = model.val(data=str(DATA / "data.yaml"), split=split, imgsz=640, batch=16,
                      project=str(ROOT / "runs"), name=f"eval_{split}", exist_ok=True, plots=True)
        res[split] = {
            "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
            "precision": float(m.box.mp), "recall": float(m.box.mr),
            "per_class": {NAMES[c]: {"P": float(m.box.p[i]), "R": float(m.box.r[i]),
                                     "AP50": float(m.box.ap50[i]), "AP50-95": float(m.box.ap[i])}
                          for i, c in enumerate(m.box.ap_class_index)},
            "speed_ms": m.speed,
        }
    for f in ("confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
        src = ROOT / "runs" / "eval_test" / f
        if src.exists():
            shutil.copy2(src, FIG / f"test_{f}")

    # 2) Phân tích lỗi theo kích thước mặt (IoU>=0.5, conf>=args.conf) trên test
    imgs = sorted((DATA / "images" / "test").glob("*.png"))
    preds = {}
    size_bins = {"nhỏ (<16px)": [0, 0], "vừa (16-32px)": [0, 0], "lớn (>32px)": [0, 0]}  # [TP, tổng GT]
    fp_total = cls_err = 0
    for p in imgs:
        r = model.predict(str(p), conf=args.conf, imgsz=640, verbose=False)[0]
        h, w = r.orig_shape
        pb = [(int(c), *xy, float(s)) for c, xy, s in
              zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        gt = load_gt(p, w, h)
        preds[p] = (gt, pb)
        used = set()
        for g in gt:
            side = np.sqrt((g[3] - g[1]) * (g[4] - g[2]))
            key = "nhỏ (<16px)" if side < 16 else "vừa (16-32px)" if side < 32 else "lớn (>32px)"
            size_bins[key][1] += 1
            best, bi = 0, -1
            for i, q in enumerate(pb):
                if i in used:
                    continue
                v = iou(g[1:5], q[1:5])
                if v > best:
                    best, bi = v, i
            if best >= 0.5:
                used.add(bi)
                if pb[bi][0] == g[0]:
                    size_bins[key][0] += 1
                else:
                    cls_err += 1
        fp_total += len(pb) - len(used)
    res["error_analysis_test"] = {
        "recall_by_size": {k: {"TP": v[0], "GT": v[1], "recall": v[0] / max(1, v[1])} for k, v in size_bins.items()},
        "localized_but_wrong_class": cls_err,
        "false_positives_no_match": fp_total,
        "conf": args.conf,
    }
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))

    # 3) Hình GT vs Pred: 4 ảnh test ngẫu nhiên
    sample = random.Random(7).sample(imgs, 4)
    fig, axes = plt.subplots(4, 2, figsize=(12, 20))
    for row, p in zip(axes, sample):
        gt, pb = preds[p]
        img = cv2.imread(str(p))
        row[0].imshow(draw(img, gt)); row[0].set_title(f"Ground truth — {p.name}", fontsize=9)
        row[1].imshow(draw(img, pb, True)); row[1].set_title(f"Dự đoán (conf≥{args.conf})", fontsize=9)
        for a in row:
            a.axis("off")
    fig.suptitle("Tập test — xanh: with_mask, cam: without_mask")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(FIG / "test_gt_vs_pred.png", dpi=110)
    plt.close(fig)

    # 4) Ca lỗi tiêu biểu: ảnh test có nhiều lỗi nhất
    def n_err(item):
        gt, pb = item
        return abs(len(gt) - len(pb)) + sum(1 for g in gt if not any(
            iou(g[1:5], q[1:5]) >= 0.5 and q[0] == g[0] for q in pb))
    worst = sorted(preds, key=lambda k: -n_err(preds[k]))[:3]
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    for row, p in zip(axes, worst):
        gt, pb = preds[p]
        img = cv2.imread(str(p))
        row[0].imshow(draw(img, gt)); row[0].set_title(f"GT — {p.name} ({len(gt)} mặt)", fontsize=9)
        row[1].imshow(draw(img, pb, True)); row[1].set_title(f"Pred ({len(pb)} box)", fontsize=9)
        for a in row:
            a.axis("off")
    fig.suptitle("Các ảnh test mô hình sai nhiều nhất")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(FIG / "test_failure_cases.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
