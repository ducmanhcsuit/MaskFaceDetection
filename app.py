"""Prototype: upload ảnh -> dò tìm người đeo / không đeo khẩu trang.

Chạy:  python app.py   rồi mở http://127.0.0.1:7860
"""
import sys
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from predict import DEFAULT_W, annotate  # noqa: E402

model = YOLO(str(DEFAULT_W))


def detect(image_rgb, conf):
    if image_rgb is None:
        return None, "Hãy upload một ảnh."
    out, (n_mask, n_nomask) = annotate(model, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), conf)
    total = n_mask + n_nomask
    if total == 0:
        summary = "Không phát hiện khuôn mặt nào (thử giảm ngưỡng confidence)."
    else:
        summary = (f"### Phát hiện {total} khuôn mặt\n"
                   f"- 🟢 **Đeo khẩu trang (with_mask):** {n_mask}\n"
                   f"- 🟠 **Không đeo / đeo sai (without_mask):** {n_nomask}\n"
                   f"- Tỉ lệ tuân thủ: **{n_mask / total:.0%}**")
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), summary


samples = sorted(str(p) for p in (ROOT / "samples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

with gr.Blocks(title="Mask Detection") as demo:
    gr.Markdown("# 😷 Phát hiện đeo khẩu trang\nYOLO11s fine-tune trên MaskFaceDataset — 2 lớp: "
                "**with_mask** (xanh) / **without_mask** (cam).")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Ảnh đầu vào")
            conf = gr.Slider(0.05, 0.9, value=0.35, step=0.05, label="Ngưỡng confidence")
            btn = gr.Button("Dò tìm", variant="primary")
        with gr.Column():
            out = gr.Image(label="Kết quả")
            txt = gr.Markdown()
    btn.click(detect, [inp, conf], [out, txt])
    inp.upload(detect, [inp, conf], [out, txt])
    if samples:
        gr.Examples(samples, inputs=inp)

if __name__ == "__main__":
    demo.launch()
