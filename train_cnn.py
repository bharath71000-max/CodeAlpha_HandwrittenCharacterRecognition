import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [str(i) for i in range(10)]


def find_fonts():
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf",
        "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    found = [p for p in candidates if Path(p).exists()]
    return found


def center_and_resize_28x28(img: Image.Image) -> np.ndarray:
    """MNIST-style preprocessing: crop tight bounding box, fit in 20x20, center on 28x28."""
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    mask = arr > 25
    if not np.any(mask):
        return np.zeros((28, 28), dtype=np.float32)

    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = img.convert("L").crop((x0, y0, x1, y1))

    w, h = crop.size
    if w > h:
        new_w = 20
        new_h = max(1, int(round(20 * h / w)))
    else:
        new_h = 20
        new_w = max(1, int(round(20 * w / h)))

    resized = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))

    out = np.asarray(canvas, dtype=np.float32) / 255.0
    return out


def generate_digit_image(digit: str, font_paths: list[str], rng: random.Random) -> np.ndarray:
    canvas = Image.new("L", (64, 64), 0)
    draw = ImageDraw.Draw(canvas)

    font_size = rng.randint(36, 48)
    font = None
    if font_paths:
        try:
            font = ImageFont.truetype(rng.choice(font_paths), font_size)
        except OSError:
            font = None
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), digit, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (64 - tw) // 2 - bbox[0] + rng.randint(-4, 4)
    y = (64 - th) // 2 - bbox[1] + rng.randint(-4, 4)
    stroke = rng.randint(0, 2)
    draw.text((x, y), digit, fill=255, font=font, stroke_width=stroke, stroke_fill=255)

    angle = rng.uniform(-20.0, 20.0)
    canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)

    if rng.random() < 0.6:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))

    arr = center_and_resize_28x28(canvas)
    # Mild pixel jitter / stroke variation
    noise = np.random.normal(0.0, 0.025, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    # Slight random shift in [-1, 1] px
    sx, sy = rng.randint(-1, 1), rng.randint(-1, 1)
    if sx != 0 or sy != 0:
        arr = np.roll(np.roll(arr, sy, axis=0), sx, axis=1)
    return arr


def generate_dataset(samples_per_class: int = 240, seed: int = 42):
    rng = random.Random(seed)
    np.random.seed(seed)
    font_paths = find_fonts()
    if not font_paths:
        print("Warning: No TrueType fonts found, falling back to default bitmap font.")

    X, y = [], []
    for cls_idx, digit in enumerate(CLASSES):
        for _ in range(samples_per_class):
            X.append(generate_digit_image(digit, font_paths, rng))
            y.append(cls_idx)

    X = np.asarray(X, dtype=np.float32)[:, None, :, :]  # (N, 1, 28, 28)
    y = np.asarray(y, dtype=np.int64)
    perm = np.random.permutation(len(y))
    return X[perm], y[perm]


def im2col_3x3(X: np.ndarray) -> np.ndarray:
    """Convert (N, 1, 28, 28) into (N, 26*26, 9) patches for fast 3x3 valid convolution."""
    windows = np.lib.stride_tricks.sliding_window_view(X, (3, 3), axis=(2, 3))
    # windows shape: (N, 1, 26, 26, 3, 3)
    return windows.reshape(X.shape[0], 26 * 26, 9)


def maxpool2x2_forward(conv_out: np.ndarray):
    """conv_out: (N, C, 26, 26) -> pooled: (N, C, 13, 13), argmax mask."""
    N, C, H, W = conv_out.shape
    reshaped = conv_out.reshape(N, C, H // 2, 2, W // 2, 2)
    pooled = reshaped.max(axis=(3, 5))
    mask = reshaped == pooled[:, :, :, None, :, None]
    return pooled, mask


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward(X, W_conv, b_conv, W1, b1, W2, b2):
    N = X.shape[0]
    C = W_conv.shape[0]
    cols = im2col_3x3(X)  # (N, 676, 9)
    conv_raw = np.einsum("npi,ci->npc", cols, W_conv.reshape(C, 9)) + b_conv[None, None, :]
    conv_map = conv_raw.transpose(0, 2, 1).reshape(N, C, 26, 26)
    relu1 = np.maximum(0.0, conv_map)
    pooled, pool_mask = maxpool2x2_forward(relu1)
    flat = pooled.reshape(N, -1)
    h_pre = flat @ W1 + b1
    h = np.maximum(0.0, h_pre)
    logits = h @ W2 + b2
    probs = softmax(logits)
    cache = (cols, conv_map, pool_mask, flat, h_pre, h, probs)
    return probs, cache


def train(epochs: int = 12, batch_size: int = 64, lr: float = 0.04, samples_per_class: int = 240):
    X, y = generate_dataset(samples_per_class=samples_per_class)
    split = int(len(y) * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(42)
    num_filters = 8
    flat_dim = num_filters * 13 * 13
    hidden_dim = 48
    num_classes = len(CLASSES)

    # He initialization
    W_conv = (rng.standard_normal((num_filters, 1, 3, 3)) * np.sqrt(2.0 / 9.0)).astype(np.float32)
    b_conv = np.zeros(num_filters, dtype=np.float32)
    W1 = (rng.standard_normal((flat_dim, hidden_dim)) * np.sqrt(2.0 / flat_dim)).astype(np.float32)
    b1 = np.zeros(hidden_dim, dtype=np.float32)
    W2 = (rng.standard_normal((hidden_dim, num_classes)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros(num_classes, dtype=np.float32)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(y_tr))
        X_tr_ep, y_tr_ep = X_tr[perm], y_tr[perm]

        for start in range(0, len(y_tr), batch_size):
            xb = X_tr_ep[start : start + batch_size]
            yb = y_tr_ep[start : start + batch_size]
            bs = len(yb)

            probs, (cols, conv_map, pool_mask, flat, h_pre, h, _) = forward(
                xb, W_conv, b_conv, W1, b1, W2, b2
            )

            dlogits = probs.copy()
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs

            dW2 = h.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ W2.T
            dh[h_pre <= 0] = 0.0

            dW1 = flat.T @ dh
            db1 = dh.sum(axis=0)
            dflat = dh @ W1.T

            dpooled = dflat.reshape(bs, num_filters, 13, 13)
            # Backprop through 2x2 maxpool
            drelu1 = (pool_mask * dpooled[:, :, :, None, :, None]).reshape(bs, num_filters, 26, 26)
            dconv = drelu1 * (conv_map > 0)
            dconv_flat = dconv.reshape(bs, num_filters, 26 * 26).transpose(0, 2, 1)  # (N, 676, C)

            dW_conv = np.einsum("npc,npi->ci", dconv_flat, cols).reshape(num_filters, 1, 3, 3)
            db_conv = dconv_flat.sum(axis=(0, 1))

            # SGD update with light L2 weight decay
            wd = 1e-4
            W2 -= lr * (dW2 + wd * W2)
            b2 -= lr * db2
            W1 -= lr * (dW1 + wd * W1)
            b1 -= lr * db1
            W_conv -= lr * (dW_conv + wd * W_conv)
            b_conv -= lr * db_conv

        val_probs, _ = forward(X_va, W_conv, b_conv, W1, b1, W2, b2)
        val_pred = np.argmax(val_probs, axis=1)
        val_acc = float(np.mean(val_pred == y_va))
        val_loss = float(-np.mean(np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-7, 1.0))))
        if epoch in (1, 4, 8, epochs):
            print(f"Epoch {epoch:2d}/{epochs} | val_loss: {val_loss:.4f} | val_acc: {val_acc * 100:.2f}%")

    out_npz = MODELS_DIR / "cnn_model.npz"
    np.savez(
        out_npz,
        W_conv=W_conv.astype(np.float32),
        b_conv=b_conv.astype(np.float32),
        W1=W1.astype(np.float32),
        b1=b1.astype(np.float32),
        W2=W2.astype(np.float32),
        b2=b2.astype(np.float32),
        classes=np.array(CLASSES),
    )

    meta = {
        "model": "NumPy_CNN_28x28",
        "architecture": "Conv2D(8, 3x3) -> ReLU -> MaxPool(2x2) -> Dense(48) -> ReLU -> Softmax(10)",
        "classes": CLASSES,
        "val_accuracy": round(val_acc, 4),
        "val_loss": round(val_loss, 4),
        "samples_trained": len(y_tr),
        "samples_validated": len(y_va),
    }
    (BASE_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {out_npz} | Val Accuracy: {val_acc * 100:.2f}% | Val Loss: {val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-class", type=int, default=240)
    args = parser.parse_args()
    train(epochs=args.epochs, samples_per_class=args.samples_per_class)


if __name__ == "__main__":
    main()
