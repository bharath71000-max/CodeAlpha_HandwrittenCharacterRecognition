# Handwritten Character Recognition (`CodeAlpha_HandwrittenCharacterRecognition`)

Convolutional Neural Network (CNN) implemented from scratch in pure NumPy to recognize handwritten digits (`0–9`) with a Flask API, interactive HTML5 drawing canvas, and image upload support. Lightweight enough to run anywhere and deploy cleanly on Render Free Tier with zero TensorFlow/PyTorch memory bloat.

## Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
├── app.py                # Flask API + MNIST-style 28x28 centering preprocessor
├── train_cnn.py          # Pure NumPy CNN trainer (Conv2D -> ReLU -> MaxPool -> Dense -> Softmax)
├── requirements.txt      # flask, numpy, pillow, gunicorn
├── model_metadata.json   # Saved architecture and validation metrics
├── models/
│   └── cnn_model.npz     # Pre-trained CNN weights
├── templates/
│   └── index.html        # Interactive drawing canvas + image upload UI
├── Procfile              # Render start command (web: gunicorn app:app)
├── .gitignore
└── README.md
```

## Quick Start (Windows PowerShell — Python 3.11)

```powershell
# 1. Create ONE clean virtual environment with Python 3.11
& "C:\Users\EZHILS 57\AppData\Roaming\uv\python\cpython-3.11.18-windows-x86_64-none\python.exe" -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app (pre-trained model is already included)
python app.py
```

Open `http://127.0.0.1:5002` in your browser.

## API Endpoints

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive HTML5 drawing canvas & image upload UI |
| `GET` | `/health` | Health check + loaded model metadata |
| `POST` | `/predict` | Accepts base64 PNG JSON (`{"image": "..."}`) or multipart `file` upload |

## Deploy on Render (Free Tier)

1. Push this folder to GitHub (`CodeAlpha_HandwrittenCharacterRecognition`).
2. Create a new **Web Service** on Render connected to the repo.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `gunicorn app:app`
5. Environment Variable: `PYTHON_VERSION` = `3.11.9`
