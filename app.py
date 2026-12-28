import base64
import io
import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cnn_model.npz"
META_PATH = BASE_DIR / "model_metadata.json"

app = Flask(__name__)


def load_artifact():
    if not MODEL_PATH.exists():
        return None
    data = np.load(MODEL_PATH, allow_pickle=False)
    return {
        "W_conv": np.asarray(data["W_conv"], dtype=np.float32),
        "b_conv": np.asarray(data["b_conv"], dtype=np.float32),
        "W1": np.asarray(data["W1"], dtype=np.float32),
        "b1": np.asarray(data["b1"], dtype=np.float32),
        "W2": np.asarray(data["W2"], dtype=np.float32),
        "b2": np.asarray(data["b2"], dtype=np.float32),
        "classes": [str(c) for c in data["classes"]],
    }


artifact = load_artifact()
metadata = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}


def preprocess_image(img: Image.Image) -> np.ndarray:
    """Convert any uploaded or canvas image into centered MNIST-style (1, 1, 28, 28) tensor."""
    gray = img.convert("L")
    arr = np.asarray(gray, dtype=np.float32)

    # Auto-invert light-background photos (dark ink on white paper) to match white-on-black training
    if float(np.mean(arr)) > 127.0:
        gray = ImageOps.invert(gray)
        arr = np.asarray(gray, dtype=np.float32)

    mask = arr > 25
    if not np.any(mask):
        return np.zeros((1, 1, 28, 28), dtype=np.float32)

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = gray.crop((x0, y0, x1, y1))

    w, h = crop.size
    if w > h:
        new_w = 20
        new_h = max(1, int(round(20 * h / w)))
    else:
        new_h = 20
        new_w = max(1, int(round(20 * w / h)))

    resized = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(resized, ((28 - new_w) // 2, (28 - new_h) // 2))

    out = np.asarray(canvas, dtype=np.float32) / 255.0
    return out[None, None, :, :]


def predict_probs(x: np.ndarray) -> np.ndarray:
    W_conv = artifact["W_conv"]
    b_conv = artifact["b_conv"]
    W1 = artifact["W1"]
    b1 = artifact["b1"]
    W2 = artifact["W2"]
    b2 = artifact["b2"]

    C = W_conv.shape[0]
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    cols = windows.reshape(1, 26 * 26, 9)
    conv_raw = np.einsum("npi,ci->npc", cols, W_conv.reshape(C, 9)) + b_conv[None, None, :]
    conv_map = conv_raw.transpose(0, 2, 1).reshape(1, C, 26, 26)
    relu1 = np.maximum(0.0, conv_map)
    pooled = relu1.reshape(1, C, 13, 2, 13, 2).max(axis=(3, 5))
    flat = pooled.reshape(1, -1)
    h = np.maximum(0.0, flat @ W1 + b1)
    logits = h @ W2 + b2
    logits -= np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(logits)
    return (exp_z / np.sum(exp_z, axis=1, keepdims=True))[0]


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": artifact is not None, "metadata": metadata})


@app.get("/")
def index():
    return render_template("index.html", metadata=metadata)


@app.post("/predict")
def predict():
    if artifact is None:
        return jsonify({"error": "Run train_cnn.py first to generate models/cnn_model.npz"}), 500

    img = None
    if "file" in request.files and request.files["file"].filename:
        img = Image.open(request.files["file"].stream)
    else:
        payload = request.get_json(silent=True) or {}
        data_url = payload.get("image", "")
        if data_url:
            if "," in data_url:
                data_url = data_url.split(",", 1)[1]
            raw = base64.b64decode(data_url)
            img = Image.open(io.BytesIO(raw))

    if img is None:
        return jsonify({"error": "Draw a digit or upload an image first."}), 400

    x = preprocess_image(img)
    if float(np.sum(x)) == 0.0:
        return jsonify({"error": "Canvas is empty. Draw a digit first."}), 400

    probs = predict_probs(x)
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    classes = artifact["classes"]

    top_3 = [
        {"label": classes[int(i)], "probability": round(float(probs[int(i)]), 4)}
        for i in order[:3]
    ]
    return jsonify(
        {
            "prediction": classes[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "top_3": top_3,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002, debug=False)
