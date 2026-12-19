"""Flask app: serves the React interface and the /api/predict endpoint.

Local:   python image_analysis/app.py           (http://127.0.0.1:5000)
Hosted:  gunicorn image_analysis.app:app        (see Dockerfile)
"""

import base64
import io
import os
from pathlib import Path
import time

import cv2
from flask import Flask, jsonify, request, send_from_directory
import numpy as np
from PIL import Image, ImageOps
import torch

from image_analysis.modeling.train import EVAL_TF, MODELS, TwoViewNet

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend" / "dist"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # two photos, up to 10 MB each

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = Path(os.environ.get("MODEL_PATH", MODELS / "resnet18_full_weighted.pt"))
MODEL_VERSION = os.environ.get("MODEL_VERSION", "resnet18-two-view-weighted-v1")

# Free hosting tiers give only a couple of CPU cores; more threads than cores slows inference.
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", max(1, (os.cpu_count() or 2)))))

_model = None


def get_model():
    global _model
    if _model is None:
        if not CKPT.exists():
            repo = os.environ.get("MODEL_REPO")
            if not repo:
                raise FileNotFoundError(f"No checkpoint at {CKPT} and MODEL_REPO is not set.")
            from huggingface_hub import hf_hub_download

            CKPT.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download(repo, CKPT.name, local_dir=CKPT.parent)
        m = TwoViewNet(pretrained=False).to(DEVICE)
        m.load_state_dict(torch.load(CKPT, map_location=DEVICE))
        m.eval()
        _model = m
    return _model


def auto_crop(pil_img, margin_frac=0.02, min_area_frac=0.15, max_area_frac=0.90):
    """Crop to the card's rectangular boundary if one is confidently found.

    Returns (image, cropped). RETR_TREE lets a card boundary nested inside the
    photo's own border be found; near-full-image contours are rejected.
    """
    img = np.array(pil_img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 20, 80)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    img_area = h * w
    best, best_area = None, 0
    for c in contours:
        area = cv2.contourArea(c)
        if not (min_area_frac <= area / img_area <= max_area_frac):
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if not (1.1 <= ch / max(cw, 1) <= 2.0):
            continue
        if area > best_area:
            best_area, best = area, (x, y, cw, ch)

    if best is None:
        return pil_img, False

    x, y, cw, ch = best
    mx, my = int(cw * margin_frac), int(ch * margin_frac)
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w, x + cw + mx), min(h, y + ch + my)
    if (x1 - x0) < w * 0.3 or (y1 - y0) < h * 0.3:
        return pil_img, False
    return pil_img.crop((x0, y0, x1, y1)), True


def prepare(file_storage):
    """Read an upload, fix orientation, crop. Returns (tensor, preview data URL, cropped)."""
    img = Image.open(io.BytesIO(file_storage.read()))
    img = ImageOps.exif_transpose(img).convert("RGB")  # respect phone camera rotation
    if img.width > img.height:
        img = img.rotate(90, expand=True)
    img, cropped = auto_crop(img)

    preview = img.copy()
    preview.thumbnail((360, 504))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    return EVAL_TF(img).unsqueeze(0), data_url, cropped


@app.post("/api/predict")
def predict():
    if "front" not in request.files or "back" not in request.files:
        return jsonify({"error": "Add a photo of both the front and the back."}), 400

    try:
        front, front_url, front_cropped = prepare(request.files["front"])
        back, back_url, back_cropped = prepare(request.files["back"])
    except (OSError, ValueError, cv2.error):  # PIL raises UnidentifiedImageError (an OSError)
        return jsonify({"error": "One of the photos couldn't be read. Use a JPG or PNG."}), 400

    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    start = time.perf_counter()
    with torch.no_grad():
        pred = model(front.to(DEVICE), back.to(DEVICE)).clamp(1, 10).item()
    inference_ms = round((time.perf_counter() - start) * 1000, 1)
    app.logger.info("prediction %.2f in %.1f ms", pred, inference_ms)

    return jsonify(
        {
            "grade_raw": pred,
            "grade_rounded": round(pred),
            "front_crop": front_url,
            "back_crop": back_url,
            "front_cropped": front_cropped,
            "back_cropped": back_cropped,
            "inference_ms": inference_ms,
            "model_version": MODEL_VERSION,
        }
    )


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": _model is not None,
            "model_version": MODEL_VERSION,
            "device": DEVICE,
        }
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "The photos are too large. Keep each one under 10 MB."}), 413


# Serve the built React app; any non-API path falls back to index.html.
@app.get("/")
@app.get("/<path:path>")
def frontend(path="index.html"):
    if not FRONTEND.exists():
        return "Frontend not built. Run `npm run build` in the frontend folder.", 500
    if (FRONTEND / path).is_file():
        return send_from_directory(FRONTEND, path)
    return send_from_directory(FRONTEND, "index.html")


# In the container, load the weights at startup so the first visitor isn't the one who waits.
if os.environ.get("PRELOAD_MODEL") == "1":
    try:
        get_model()
    except FileNotFoundError as e:
        app.logger.warning("Model not loaded at startup: %s", e)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
