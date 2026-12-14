"""Chuyển MaskFaceDataset (Pascal VOC XML) sang định dạng YOLO, gộp về 2 lớp và chia train/val/test.

Ánh xạ lớp:
    with_mask              -> 0 (with_mask)     : đeo khẩu trang đúng
    without_mask           -> 1 (without_mask)  : không đeo
    mask_weared_incorrect  -> 1 (without_mask)  : đeo sai => KHÔNG được tính là "đeo đúng"

Chạy:  python src/prepare_data.py
"""
from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "MaskFaceDataset"
OUT = ROOT / "data" / "yolo"
FIG = ROOT / "docs" / "figures"

CLASSES = ["with_mask", "without_mask"]
CLASS_MAP = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 1}
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    w = int(root.find("size/width").text)
    h = int(root.find("size/height").text)
    objs = []
    for o in root.findall("object"):
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        objs.append((o.find("name").text, x1, y1, x2, y2))
    return root.find("filename").text, w, h, objs


def to_yolo(w, h, x1, y1, x2, y2):
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def main():
    records = [parse_voc(p) for p in sorted(SRC.glob("annotations/*.xml"))]

    # Chia ngẫu nhiên có phân tầng thô: ảnh chứa >=1 khuôn mặt "không đeo đúng" chia riêng,
    # để tỉ lệ lớp thiểu số ở 3 tập tương đương nhau.
    rng = random.Random(SEED)
    has_neg = [r for r in records if any(CLASS_MAP[o[0]] == 1 for o in r[3])]
    only_pos = [r for r in records if r not in has_neg]
    splits = {k: [] for k in SPLIT}
    for group in (has_neg, only_pos):
        rng.shuffle(group)
        n = len(group)
        n_tr, n_va = round(n * SPLIT["train"]), round(n * SPLIT["val"])
        splits["train"] += group[:n_tr]
        splits["val"] += group[n_tr:n_tr + n_va]
        splits["test"] += group[n_tr + n_va:]

    if OUT.exists():
        shutil.rmtree(OUT)
    stats = {"orig_class_counts": Counter(), "split": {}}
    box_areas, boxes_per_img, img_sizes, px_sides = [], [], [], []

    for split, recs in splits.items():
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        cnt = Counter()
        for fname, w, h, objs in recs:
            shutil.copy2(SRC / "images" / fname, OUT / "images" / split / fname)
            lines = []
            for name, *box in objs:
                stats["orig_class_counts"][name] += 1
                cid = CLASS_MAP[name]
                cnt[CLASSES[cid]] += 1
                xc, yc, bw, bh = to_yolo(w, h, *box)
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                box_areas.append(bw * bh)
                px_sides.append(((box[2] - box[0]) * (box[3] - box[1])) ** 0.5)
            (OUT / "labels" / split / (Path(fname).stem + ".txt")).write_text("\n".join(lines))
            boxes_per_img.append(len(objs))
            img_sizes.append((w, h))
        stats["split"][split] = {"images": len(recs), **cnt}

    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES))
    )

    stats.update(
        total_images=len(records),
        total_boxes=len(box_areas),
        boxes_per_img_mean=sum(boxes_per_img) / len(boxes_per_img),
        boxes_per_img_max=max(boxes_per_img),
        img_size_counts=Counter(f"{w}x{h}" for w, h in img_sizes).most_common(5),
        box_side_px_median=sorted(px_sides)[len(px_sides) // 2],
        ratio_side_lt16px=sum(x < 16 for x in px_sides) / len(px_sides),
        ratio_side_lt32px=sum(x < 32 for x in px_sides) / len(px_sides),
    )
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    make_figures(stats, box_areas, boxes_per_img, splits)


def make_figures(stats, box_areas, boxes_per_img, splits):
    import cv2

    FIG.mkdir(parents=True, exist_ok=True)
    colors = {"with_mask": "#2a9d8f", "without_mask": "#e76f51", "mask_weared_incorrect": "#e9c46a"}

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    oc = stats["orig_class_counts"]
    names = ["with_mask", "without_mask", "mask_weared_incorrect"]
    bars = ax[0].bar(names, [oc[n] for n in names], color=[colors[n] for n in names])
    ax[0].bar_label(bars)
    ax[0].set_title("Số bbox theo nhãn gốc (3 lớp)")
    ax[0].tick_params(axis="x", labelsize=8)

    sp = list(stats["split"])
    x = range(len(sp))
    for i, c in enumerate(CLASSES):
        vals = [stats["split"][s].get(c, 0) for s in sp]
        b = ax[1].bar([xi + i * 0.4 for xi in x], vals, 0.4, label=c, color=colors[c])
        ax[1].bar_label(b, fontsize=8)
    ax[1].set_xticks([xi + 0.2 for xi in x], [f"{s}\n({stats['split'][s]['images']} ảnh)" for s in sp])
    ax[1].set_title("Số bbox sau khi gộp về 2 lớp, theo tập")
    ax[1].legend()

    import numpy as np

    side = np.sqrt(np.array(box_areas)) * 100
    ax[2].hist(side, bins=50, color="#457b9d")
    ax[2].set_xlabel("sqrt(diện tích bbox / diện tích ảnh) (%)")
    ax[2].set_ylabel("Số bbox")
    ax[2].set_title(f"Kích thước bbox (TB {np.mean(boxes_per_img):.1f} mặt/ảnh)")
    fig.tight_layout()
    fig.savefig(FIG / "dataset_stats.png", dpi=150)
    plt.close(fig)

    # Ảnh mẫu kèm nhãn gốc
    sample = random.Random(1).sample(splits["train"], 6)
    bgr = {"with_mask": (143, 157, 42), "without_mask": (81, 111, 231), "mask_weared_incorrect": (106, 196, 233)}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for a, (fname, w, h, objs) in zip(axes.ravel(), sample):
        img = cv2.imread(str(SRC / "images" / fname))
        for name, x1, y1, x2, y2 in objs:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), bgr[name], 2)
        a.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        a.set_title(f"{fname} ({len(objs)} mặt)", fontsize=9)
        a.axis("off")
    fig.suptitle("Ảnh mẫu với nhãn gốc — xanh: with_mask, cam: without_mask, vàng: mask_weared_incorrect")
    fig.tight_layout()
    fig.savefig(FIG / "dataset_samples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
