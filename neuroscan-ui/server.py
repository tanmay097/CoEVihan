"""
NeuroScan UI — thin local server around the Tran10 backend.

The backend (Tran10/code.ipynb + model_seed_*.keras) is used as-is and never
modified. This file only loads the saved models and mirrors the notebook's
inference steps (preprocessing, 3-seed ensemble mean, best_t thresholds,
ordinal_to_label, confidence formula, Grad-CAM on models_list[0]) so the
browser frontend can call them over HTTP.

Run:  ./run.sh          (or: TF_USE_LEGACY_KERAS=1 .venv/bin/python server.py)
Open: http://127.0.0.1:8000
"""

import os

# The .keras files were saved with Keras 2.15; load them through tf-keras.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import base64
import io
import json
import mimetypes
import secrets
import threading
import time
import urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image

from report import build_report

HERE = Path(__file__).resolve().parent
BACKEND_DIR = Path(os.environ.get("TRAN10_DIR", HERE.parent / "Tran10")).resolve()
STATIC_DIR = HERE / "static"
TEST_DIR = BACKEND_DIR / "dataset" / "test"
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))
MAX_UPLOAD = 15 * 1024 * 1024

# ── Values copied from the notebook (cell 27) ───────────────────────────────
IMG_SIZE = 128
SEEDS = [42, 100, 7]
CLASS_NAMES = [
    "Mild Impairment",
    "Moderate Impairment",
    "No Impairment",
    "Very Mild Impairment",
]
BEST_T = [0.54, 0.48, 0.49]
LAST_CONV_LAYER = "conv5_block16_concat"


def coral_loss(y_true, y_pred):
    return tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))


def ordinal_to_label(pred, thresholds):
    return np.sum(pred > thresholds, axis=1)


# ── Model loading ───────────────────────────────────────────────────────────
MODELS = []
GRAD_MODEL = None
LOCK = threading.Lock()

# Recent analyses kept in memory so a PDF report can be generated from the
# exact server-side result (not from data echoed back by the browser).
RESULTS = OrderedDict()
MAX_RESULTS = 100


def load_models():
    global GRAD_MODEL
    for seed in SEEDS:
        path = BACKEND_DIR / f"model_seed_{seed}.keras"
        t = time.time()
        m = tf.keras.models.load_model(
            str(path), custom_objects={"coral_loss": coral_loss}, compile=False
        )
        MODELS.append(m)
        print(f"  loaded {path.name} in {time.time() - t:.1f}s")
    cam_model = MODELS[0]  # notebook: model_for_cam = models_list[0]
    GRAD_MODEL = tf.keras.models.Model(
        inputs=cam_model.inputs,
        outputs=[cam_model.get_layer(LAST_CONV_LAYER).output, cam_model.output],
    )


# ── Inference (mirrors notebook cells 4, 13, 28) ────────────────────────────
def preprocess(raw: bytes):
    img = tf.io.decode_image(raw, channels=1, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.cast(img, tf.float32) / 255.0
    grey = img
    img = tf.image.grayscale_to_rgb(img)
    return tf.expand_dims(img, axis=0), grey.numpy()[..., 0]


def gaussian_blur_25(a):
    """Equivalent of cv2.GaussianBlur(a, (25, 25), 0): sigma 4.1, reflect-101 borders."""
    k = 25
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    x = np.arange(k) - k // 2
    w = np.exp(-(x ** 2) / (2 * sigma ** 2))
    w /= w.sum()
    p = np.pad(a, k // 2, mode="reflect")
    p = np.apply_along_axis(lambda r: np.convolve(r, w, mode="valid"), 1, p)
    p = np.apply_along_axis(lambda c: np.convolve(c, w, mode="valid"), 0, p)
    return p.astype(np.float32)


def gradcam(img_input):
    with tf.GradientTape() as tape:
        conv_outputs, predictions = GRAD_MODEL(img_input, training=False)
        class_idx = tf.argmax(predictions[0])
        class_channel = predictions[:, class_idx]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = conv_outputs[0] @ pooled[..., tf.newaxis]
    heat = tf.squeeze(heat)
    heat = tf.maximum(heat, 0)
    heat = (heat / (tf.math.reduce_max(heat) + 1e-8)).numpy().astype(np.float32)

    # Upsample + Gaussian blur (cv2 25x25 kernel ≈ sigma 4.1), renormalise.
    h = Image.fromarray(heat, mode="F").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    h = gaussian_blur_25(np.asarray(h, dtype=np.float32))
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    return h


def to_png(arr_uint8):
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return buf.getvalue()


def to_png_b64(png: bytes):
    return "data:image/png;base64," + base64.b64encode(png).decode()


def analyse(raw: bytes):
    t0 = time.time()
    img_input, grey = preprocess(raw)

    per_model = [m(img_input, training=False).numpy() for m in MODELS]
    preds = np.mean(per_model, axis=0)
    pred_label = int(ordinal_to_label(preds, BEST_T)[0])

    ov = preds[0]
    class_probs = np.clip([1.0 - ov[0], ov[0] - ov[1], ov[1] - ov[2], ov[2]], 0, 1)
    confidence = float(class_probs[pred_label]) * 100

    heat = gradcam(img_input)

    # Overlay exactly like the notebook: 55% brain + 45% jet heatmap.
    grey_rgb = np.repeat((grey * 255.0)[..., None], 3, axis=2)
    jet = colormaps["jet"](heat)[..., :3] * 255.0
    overlay = np.clip(grey_rgb * 0.55 + jet * 0.45, 0, 255).astype(np.uint8)
    heat_rgba = (colormaps["jet"](heat) * 255).astype(np.uint8)
    heat_rgba[..., 3] = (np.clip(heat, 0, 1) * 255).astype(np.uint8)

    ys, xs = np.where(heat > 0.55)
    box = None
    if len(xs):
        pad = 8
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(IMG_SIZE, xs.max() + 1 + pad), min(IMG_SIZE, ys.max() + 1 + pad)
        box = [x / IMG_SIZE for x in (x0, y0, x1 - x0, y1 - y0)]

    png_input = to_png((grey * 255).astype(np.uint8))
    png_overlay = to_png(overlay)
    result = {
        "label": pred_label,
        "class_name": CLASS_NAMES[pred_label],
        "confidence": round(confidence, 2),
        "class_probs": [round(float(p), 4) for p in class_probs],
        "ordinal": [round(float(v), 4) for v in ov],
        "thresholds": BEST_T,
        "models": [
            {
                "seed": seed,
                "ordinal": [round(float(v), 4) for v in p[0]],
                "label": int(ordinal_to_label(p, BEST_T)[0]),
            }
            for seed, p in zip(SEEDS, per_model)
        ],
        "images": {
            "input": to_png_b64(png_input),
            "overlay": to_png_b64(png_overlay),
            "heatmap": to_png_b64(to_png(heat_rgba)),
        },
        "focus_box": box,
        "elapsed_ms": int((time.time() - t0) * 1000),
    }
    return result, png_input, png_overlay


def remember(result, png_input, png_overlay, file_name, truth):
    rid = "NS-" + time.strftime("%Y%m%d") + "-" + secrets.token_hex(3).upper()
    RESULTS[rid] = {
        "id": rid,
        "created": time.time(),
        "result": result,
        "png_input": png_input,
        "png_overlay": png_overlay,
        "file_name": file_name,
        "truth": truth if truth in CLASS_NAMES else None,
    }
    while len(RESULTS) > MAX_RESULTS:
        RESULTS.popitem(last=False)
    return rid


def header_text(value, limit=160):
    return urllib.parse.unquote(value or "").strip()[:limit] or None


def list_samples(per_class=4):
    out = []
    for name in CLASS_NAMES:
        folder = TEST_DIR / name
        if not folder.is_dir():
            continue
        files = sorted(
            f.name for f in folder.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        step = max(1, len(files) // per_class)
        for f in files[::step][:per_class]:
            out.append({
                "class_name": name,
                "label": CLASS_NAMES.index(name),
                "file": f,
                "url": "/samples/" + urllib.parse.quote(f"{name}/{f}"),
            })
    return out


# ── HTTP ────────────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    server_version = "NeuroScanUI/1.0"

    def log_message(self, fmt, *args):
        print(f"  {self.command} {self.path.split('?')[0]} → {args[1] if len(args) > 1 else ''}")

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _file(self, base: Path, rel: str):
        target = (base / rel).resolve()
        if base.resolve() not in target.parents or not target.is_file():
            return self._json(404, {"error": "Not found"})
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        self._send(200, target.read_bytes(), ctype)

    def do_GET(self):
        path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
        if path == "/api/health":
            return self._json(200, {
                "ready": len(MODELS) == len(SEEDS),
                "seeds": SEEDS,
                "class_names": CLASS_NAMES,
                "thresholds": BEST_T,
                "img_size": IMG_SIZE,
                "backend": BACKEND_DIR.name,
            })
        if path == "/api/samples":
            return self._json(200, {"samples": list_samples()})
        if path.startswith("/api/report/"):
            entry = RESULTS.get(path[len("/api/report/"):])
            if not entry:
                return self._json(404, {"error": "This scan is no longer on the server. Run the analysis again to get a report."})
            try:
                pdf = build_report(entry, CLASS_NAMES, SEEDS, BEST_T, IMG_SIZE)
            except Exception as e:  # noqa: BLE001
                return self._json(500, {"error": f"Report generation failed: {e}"})
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(len(pdf)))
            self.send_header("Content-Disposition", f'attachment; filename="NeuroScan-{entry["id"]}.pdf"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(pdf)
            return
        if path.startswith("/samples/"):
            return self._file(TEST_DIR, path[len("/samples/"):])
        if path in ("/", ""):
            path = "/index.html"
        return self._file(STATIC_DIR, path.lstrip("/"))

    def do_POST(self):
        if urllib.parse.urlparse(self.path).path != "/api/predict":
            return self._json(404, {"error": "Not found"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._json(400, {"error": "No image received."})
        if length > MAX_UPLOAD:
            return self._json(413, {"error": "Image is larger than 15 MB."})
        raw = self.rfile.read(length)
        try:
            with LOCK:
                result, png_input, png_overlay = analyse(raw)
                result["id"] = remember(
                    result, png_input, png_overlay,
                    header_text(self.headers.get("X-File-Name")),
                    header_text(self.headers.get("X-Ground-Truth")),
                )
        except tf.errors.InvalidArgumentError:
            return self._json(415, {"error": "That file isn't a readable JPG or PNG image."})
        except Exception as e:  # noqa: BLE001
            return self._json(500, {"error": f"Analysis failed: {e}"})
        self._json(200, result)


def main():
    print(f"Backend: {BACKEND_DIR}")
    load_models()
    print("Warming up…")
    blank = io.BytesIO()
    Image.new("L", (IMG_SIZE, IMG_SIZE)).save(blank, format="PNG")
    analyse(blank.getvalue())  # warm-up, not stored
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"\n  NeuroScan UI ready → http://{HOST}:{PORT}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
