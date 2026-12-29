"""
Image -> 3D relief (STL) for CNC wood carving.

Run:
    pip install -r requirements.txt
    python cnc_relief_app.py
"""
import base64
import html
import json
import os
import struct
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


DETAIL, SMOOTH = 0.20, 0.5  # tuned for wood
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


def write_glb(height, path, width_mm, relief_mm):
    """Upright, wood-coloured model for the on-screen 3D view."""
    step = max(1, max(height.shape) // 350)
    hm = height[::step, ::step]
    h, w = hm.shape
    s = 2.0 / max(h - 1, w - 1)  # longest side = 2 units
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    z = hm * relief_mm * s * step * (height.shape[1] - 1) / width_mm
    pos = np.stack([(cols - (w - 1) / 2) * s, ((h - 1) / 2 - rows) * s, z],
                   axis=-1).reshape(-1, 3).astype("<f4")

    # bake light into the colours; deeper areas are darker
    lit = shade(hm, width_mm * (w - 1) * step / (height.shape[1] - 1),
                relief_mm) / 255.0
    lit *= (0.6 + 0.4 * hm)[..., None]
    col = (lit ** 2.2).reshape(-1, 3).astype("<f4")

    idx = np.arange(h * w).reshape(h, w)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tri = np.vstack([np.stack([a, c, b], 1),
                     np.stack([b, c, d], 1)]).astype("<u4")

    blobs = [pos.tobytes(), col.tobytes(), tri.tobytes()]
    offsets = np.cumsum([0] + [len(x) for x in blobs]).tolist()
    gltf = {
        "asset": {"version": "2.0"}, "scene": 0,
        "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "extensionsUsed": ["KHR_materials_unlit"],
        "materials": [{"doubleSided": True,
                       "extensions": {"KHR_materials_unlit": {}}}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "COLOR_0": 1},
            "indices": 2, "material": 0}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos),
             "type": "VEC3", "min": pos.min(0).tolist(),
             "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(col),
             "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": tri.size,
             "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": o, "byteLength": len(x)}
                        for o, x in zip(offsets, blobs)],
        "buffers": [{"byteLength": offsets[-1]}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    data = b"".join(blobs)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(data)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(data), 0x004E4942) + data)


def viewer(glb_path):
    """3D view that spins by itself; drag to turn it, scroll to zoom."""
    data = base64.b64encode(Path(glb_path).read_bytes()).decode()
    page = (
        '<script type="module" src="https://cdn.jsdelivr.net/npm/'
        '@google/model-viewer@4.0.0/dist/model-viewer.min.js"></script>'
        '<body style="margin:0;background:#1f1f24">'
        '<model-viewer src="data:model/gltf-binary;base64,' + data + '" '
        'camera-controls auto-rotate auto-rotate-delay="0" '
        'rotation-per-second="25deg" interaction-prompt="none" '
        'style="width:100%;height:100vh"></model-viewer></body>')
    return (f'<iframe srcdoc="{html.escape(page)}" '
            'style="width:100%;height:650px;border:0"></iframe>')


def convert(img, preset, custom_mm, width_mm, base_mm, keep_bg,
            invert, max_px):
    if img is None:
        raise gr.Error("Please upload an image first.")
    relief_mm = THICKNESS.get(preset, custom_mm)
    height = make_heightmap(img, DETAIL, SMOOTH, keep_bg, invert, int(max_px))

    out = Path(tempfile.mkdtemp())
    stl, png = str(out / "relief.stl"), str(out / "heightmap.png")
    write_stl(height, stl, width_mm, relief_mm, base_mm)
    glb = str(out / "view.glb")
    write_glb(height, glb, width_mm, relief_mm)
    Image.fromarray((height * 65535).astype(np.uint16)).save(png)

    h, w = height.shape
    size = (f"{width_mm:.0f} x {width_mm * (h - 1) / (w - 1):.0f} x "
            f"{base_mm + relief_mm:.1f} mm")
    return shade(height, width_mm, relief_mm), viewer(glb), stl, png, size


with gr.Blocks(title="Relief Studio",
               theme=gr.themes.Soft(primary_hue="amber")) as demo:
    gr.Markdown("# Relief Studio\nPhoto to CNC wood carving")
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            image = gr.Image(type="pil", label="Upload image")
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
            model = gr.HTML(label="3D view")
            preview = gr.Image(label="Front view", height=500)
            with gr.Row():
                stl_file = gr.File(label="STL for ArtCAM")
                png_file = gr.File(label="16-bit heightmap")
            size = gr.Textbox(label="Finished size (W x H x thickness)")
    button.click(convert,
                 [image, preset, custom, width, base, keep_bg,
                  invert, res],
                 [preview, model, stl_file, png_file, size])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0",
                server_port=int(os.getenv("PORT", "7860")))
