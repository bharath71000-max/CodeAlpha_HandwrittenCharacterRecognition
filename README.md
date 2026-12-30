# Handwritten Digit Recognition

> A convolutional neural network built from scratch in NumPy, with a drawing canvas in the browser.

**Live demo:** (https://codealpha-handwrittencharacterrecog.vercel.app/) · CodeAlpha Machine Learning internship

The repository is named *Handwritten Character Recognition*; the current model recognises **digits 0–9**.

## Features
- Draw a digit (mouse or touch) or upload an image
- Prediction, confidence and top 3 probabilities
- Automatic inversion, cropping and centring of input
- No TensorFlow or PyTorch

## Model
```text
Input 28×28 → Conv 8 filters 3×3 → ReLU → MaxPool 2×2 → Dense 48 → ReLU → Softmax 10
```

| Metric | Value |
|---|---|
| Validation accuracy | 97.92% |
| Validation loss | 0.0885 |
| Train / validation images | 1,920 / 480 |
| Parameters | 65,514 |

> The accuracy is measured on **computer-generated digits rendered from fonts**. It has not been measured on real handwriting and will likely be lower there.

## Tech stack
Python · Flask · NumPy · Pillow · HTML5 Canvas · Vercel

## Project structure
```text
├── app.py               # API, preprocessing, inference
├── train_cnn.py         # Data generator and CNN training
├── models/cnn_model.npz
├── model_metadata.json
├── templates/index.html # Canvas UI
├── requirements.txt
└── Procfile
```

## Run locally
```bash
git clone https://github.com/bharath71000-max/CodeAlpha_HandwrittenCharacterRecognition.git
cd CodeAlpha_HandwrittenCharacterRecognition
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py        # http://127.0.0.1:5002
```

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/health` | Status and model metadata |
| POST | `/predict` | JSON `{"image": "<base64 PNG>"}` or multipart field `file` |

```bash
curl -X POST <YOUR-VERCEL-URL>/predict -F "file=@digit.png"
```
Response shape:
```json
{"prediction": "1", "confidence": 0.9944, "top_3": [{"label": "1", "probability": 0.9944}]}
```

## Deployment (Vercel)

1. Push the repository to GitHub.
2. In Vercel: **Add New → Project** and import the repository.
3. Keep the detected Flask settings. Vercel loads the `app` object in `app.py` and installs `requirements.txt`.
4. Deploy. Every push to the production branch redeploys.

The app runs as a serverless function, so the first request after idle time can be slower. `Procfile` and `gunicorn` are not used by Vercel; they are for Procfile-based hosts.

## Author
Bharath Kumar · [GitHub](https://github.com/bharath71000-max) · [LinkedIn](https://linkedin.com/in/bharath-kumar-833471391)
