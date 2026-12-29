"""
Image -> 3D relief (STL) for CNC wood carving.

Run:
    pip install -r requirements.txt
    python cnc_relief_app.py
"""
import os
import tempfile
import urllib.request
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


# Small background-removal model (about 5 MB)
BG_PATH = Path(tempfile.gettempdir()) / "u2netp.onnx"
if not BG_PATH.exists():
    urllib.request.urlretrieve(
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        BG_PATH)
bg_session = ort.InferenceSession(str(BG_PATH), options,
                                  providers=["CPUExecutionProvider"])


def subject_mask(img):
    x = np.asarray(img.resize((320, 320), Image.BICUBIC), dtype=np.float32)
    x /= max(x.max(), 1)
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    m = bg_session.run(None, {bg_session.get_inputs()[0].name: x})[0][0, 0]
    m = (m - m.min()) / (np.ptp(m) + 1e-8)
    m = Image.fromarray((m * 255).astype(np.uint8)).resize(img.size)
    return np.asarray(m) > 127


# fine detail, smoothing
STYLES = {"General": (0.15, 0.6), "Wood": (0.20, 0.5),
          "Stone": (0.10, 1.0), "Jewelry": (0.30, 0.3)}
THICKNESS = {"Shallow (6 mm)": 6, "Deep (12 mm)": 12}


def make_heightmap(img, detail, smooth, keep_bg, invert, max_px):
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))
    mask = np.ones((img.height, img.width), bool)
    if not keep_bg:
        mask = subject_mask(img)
        if mask.mean() < 0.02:
            raise gr.Error("No clear subject found. Turn on Keep background.")

    depth = predict_depth(img)
    depth = Image.fromarray(depth.astype(np.float32), mode="F")
    depth = np.array(depth.resize(img.size, Image.BICUBIC))
    low, high = depth[mask].min(), depth[mask].max()
    depth = np.clip((depth - low) / (high - low + 1e-8), 0, 1)
    if not keep_bg:
        depth = 0.15 + 0.85 * depth  # lift the subject off the flat background

    gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
    depth += detail * (gray - gaussian_filter(gray, 4))
    depth = np.clip(gaussian_filter(depth, smooth), 0, 1)
    if invert:
        depth = 1.0 - depth
    depth[~mask] = 0
    return depth


def shade(height, width_mm, relief_mm):
    """Side-lit wood-coloured picture, so the carving is easy to see."""
    step = width_mm / (height.shape[1] - 1)
    gy, gx = np.gradient(height * relief_mm, step)
    n = np.dstack([-gx, gy, np.ones_like(height)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    light = np.clip(n @ (np.array([-1.0, 1.0, 1.0]) / 3 ** 0.5), 0, 1)
    rgb = light[..., None] * [235, 170, 100] + 15
    return np.clip(rgb, 0, 255).astype(np.uint8)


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


def convert(img, style, preset, custom_mm, width_mm, base_mm, keep_bg,
            invert, max_px):
    if img is None:
        raise gr.Error("Please upload an image first.")
    relief_mm = THICKNESS.get(preset, custom_mm)
    detail, smooth = STYLES[style]
    height = make_heightmap(img, detail, smooth, keep_bg, invert, int(max_px))

    out = Path(tempfile.mkdtemp())
    stl, png = str(out / "relief.stl"), str(out / "heightmap.png")
    write_stl(height, stl, width_mm, relief_mm, base_mm)
    Image.fromarray((height * 65535).astype(np.uint16)).save(png)

    h, w = height.shape
    size = (f"{width_mm:.0f} x {width_mm * (h - 1) / (w - 1):.0f} x "
            f"{base_mm + relief_mm:.1f} mm")
    return shade(height, width_mm, relief_mm), stl, stl, png, size


with gr.Blocks(title="Relief Studio",
               theme=gr.themes.Soft(primary_hue="amber")) as demo:
    gr.Markdown("# Relief Studio\nPhoto to CNC carving model")
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            image = gr.Image(type="pil", label="Upload image")
            style = gr.Radio(list(STYLES), value="Wood", label="Application")
            preset = gr.Radio([*THICKNESS, "Custom"], value="Deep (12 mm)",
                              label="Carving depth")
            custom = gr.Slider(1, 40, 8, step=0.5, label="Custom depth (mm)")
            width = gr.Slider(50, 1000, 200, step=10, label="Width (mm)")
            base = gr.Slider(1, 30, 5, step=0.5, label="Base thickness (mm)")
            keep_bg = gr.Checkbox(True, label="Keep background")
            invert = gr.Checkbox(False, label="Invert (carve inward)")
            res = gr.Slider(200, 600, 450, step=50, label="Mesh resolution")
            button = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            preview = gr.Image(label="Carving preview", height=600)
            model = gr.Model3D(label="3D view")
            with gr.Row():
                stl_file = gr.File(label="STL for ArtCAM")
                png_file = gr.File(label="16-bit heightmap")
            size = gr.Textbox(label="Finished size (W x H x thickness)")
    button.click(convert,
                 [image, style, preset, custom, width, base, keep_bg,
                  invert, res],
                 [preview, model, stl_file, png_file, size])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",
                server_port=int(os.getenv("PORT", "7860")))
