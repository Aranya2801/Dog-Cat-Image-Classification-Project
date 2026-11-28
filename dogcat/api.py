"""Tiny HTTP wrapper so the model can be tried from a browser / curl.

    DOGCAT_RUN=runs/main/resnet18_lpft_bnfrozen/seed0 uvicorn dogcat.api:app --port 8000
    curl -F file=@my_cat.jpg localhost:8000/predict
"""

import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .predict import Predictor

app = FastAPI(title="dogcat", version="2.0")
_predictor = None
MAX_BYTES = 10 * 1024 * 1024


def get_predictor():
    global _predictor
    if _predictor is None:
        run = os.environ.get("DOGCAT_RUN", "runs/main/resnet18_lpft_bnfrozen/seed0")
        _predictor = Predictor(run)
    return _predictor


@app.get("/health")
def health():
    return {"ok": True, "run": os.environ.get("DOGCAT_RUN", "runs/main/resnet18_lpft_bnfrozen/seed0")}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "could not read that as an image") from None
    return get_predictor()(img)
