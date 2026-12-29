"""
Image -> 3D relief (STL) for CNC wood carving.

Run:
    pip install -r requirements.txt
    python cnc_relief_app.py
"""
import os
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.ndimage import gaussian_filter

# ONNX Runtime instead of PyTorch, to keep memory low on small servers
DEPTH_SIZE = int(os.getenv("DEPTH_SIZE", "392"))  # multiple of 14; max detail: 518
options = ort.SessionOptions()
options.enable_cpu_mem_arena = False
options.intra_op_num_threads = 1
session = ort.InferenceSession(
    hf_hub_download("onnx-community/depth-anything-v2-small", "onnx/model.onnx"),
    options, providers=["CPUExecutionProvider"])


def predict_depth(img):
    x = img.resize((DEPTH_SIZE, DEPTH_SIZE), Image.BICUBIC)
    x = np.asarray(x, dtype=np.float32) / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    return session.run(None, {session.get_inputs()[0].name: x})[0][0]


def make_heightmap(img, detail, smooth, invert, max_px):
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))

    # Model output: larger value = closer to camera = higher on the carving
    depth = predict_depth(img)
    depth = Image.fromarray(depth.astype(np.float32), mode="F")
    depth = np.array(depth.resize(img.size, Image.BICUBIC))
    depth = (depth - depth.min()) / (np.ptp(depth) + 1e-8)

    # Add back fine texture (hair, leaves, folds) that the depth model flattens
    gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
    depth += detail * (gray - gaussian_filter(gray, 4))

    if smooth > 0:
        depth = gaussian_filter(depth, smooth)
    depth = (depth - depth.min()) / (np.ptp(depth) + 1e-8)
    return 1.0 - depth if invert else depth


def write_stl(height, path, width_mm, relief_mm, base_mm):
    """Write a closed (watertight) solid as binary STL."""
    h, w = height.shape
    step = width_mm / (w - 1)
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    x, y = cols * step, (h - 1 - rows) * step

    top = np.stack([x, y, base_mm + height * relief_mm], axis=-1).reshape(-1, 3)
    bottom = top.copy()
    bottom[:, 2] = 0
    verts = np.vstack([top, bottom])
    n = h * w
    idx = np.arange(n).reshape(h, w)

    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    top_f = np.vstack([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    bottom_f = top_f[:, ::-1] + n

    # Border loop, counter-clockwise seen from above
    loop = np.concatenate([idx[:, 0], idx[-1, 1:],
                           idx[-2::-1, -1], idx[0, -2::-1]])
    p, q = loop[:-1], loop[1:]
    walls = np.vstack([np.stack([p, p + n, q + n], 1),
                       np.stack([p, q + n, q], 1)])

    tris = verts[np.vstack([top_f, bottom_f, walls])].astype(np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12

    data = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                      ("attr", "<u2")])
    data["n"], data["v"] = normals, tris
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(np.uint32(len(tris)).tobytes())
        f.write(data.tobytes())


def convert(img, width_mm, relief_mm, base_mm, detail, smooth, invert, max_px):
    if img is None:
        raise gr.Error("Please upload an image first.")
    height = make_heightmap(img, detail, smooth, invert, int(max_px))

    out = Path(tempfile.mkdtemp())
    stl, png = str(out / "relief.stl"), str(out / "heightmap.png")
    write_stl(height, stl, width_mm, relief_mm, base_mm)
    Image.fromarray((height * 65535).astype(np.uint16)).save(png)

    h, w = height.shape
    size = (f"{width_mm:.0f} x {width_mm * (h - 1) / (w - 1):.0f} x "
            f"{base_mm + relief_mm:.1f} mm")
    return (height * 255).astype(np.uint8), stl, stl, png, size


demo = gr.Interface(
    fn=convert,
    inputs=[
        gr.Image(type="pil", label="Photo"),
        gr.Slider(50, 1000, 200, step=10, label="Width (mm)"),
        gr.Slider(1, 40, 8, step=0.5, label="Relief depth (mm)"),
        gr.Slider(1, 30, 5, step=0.5, label="Base thickness (mm)"),
        gr.Slider(0, 1, 0.15, step=0.05, label="Fine detail"),
        gr.Slider(0, 5, 0.8, step=0.1, label="Smoothing"),
        gr.Checkbox(False, label="Invert (carve inward)"),
        gr.Slider(200, 600, 350, step=50, label="Mesh resolution (px)"),
    ],
    outputs=[
        gr.Image(label="Heightmap"),
        gr.Model3D(label="3D preview"),
        gr.File(label="STL for CAM software"),
        gr.File(label="16-bit heightmap"),
        gr.Textbox(label="Finished size (W x H x thickness)"),
    ],
    title="Photo to CNC Wood Relief",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",
                server_port=int(os.getenv("PORT", "7860")))
