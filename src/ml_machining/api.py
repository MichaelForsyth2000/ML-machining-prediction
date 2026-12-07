"""Web API: upload one cut's signals, get a tool wear estimate with a 90% interval."""

import io

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ml_machining.data import REPO_ROOT
from ml_machining.features import cut_features
from .web_page import PAGE_HTML

MODEL_PATH = REPO_ROOT / "models" / "wear_model.joblib"
CHANNELS = ["F_x", "F_y", "F_z", "M_z", "A_x", "A_y", "A_z"]
MIN_SAMPLES = 1024


class WearPrediction(BaseModel):
    """The shape of every /predict answer."""
    wear_um: float
    lower_um: float
    upper_um: float
    confidence: float
    note: str


bundle = joblib.load(MODEL_PATH)
app = FastAPI(title="Tool wear API", version="0.1.0")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    """A simple upload page for people; programs use /predict directly."""
    return PAGE_HTML


@app.get("/health")
def health():
    """Quick check that the service is up and which model it serves."""
    return {"status": "ok", "trained_on": bundle["trained_on"]}


@app.post("/predict", response_model=WearPrediction)
async def predict(file: UploadFile):
    """Estimate flank wear for one cut from its 7-channel signal CSV."""
    try:
        signals = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read the file as a CSV.")

    missing = [c for c in CHANNELS if c not in signals.columns]
    if missing:
        raise HTTPException(422, f"Missing columns: {missing}")
    if len(signals) < MIN_SAMPLES:
        raise HTTPException(422, f"Need at least {MIN_SAMPLES} samples, got {len(signals)}.")

    features = cut_features(signals[CHANNELS])
    X = pd.DataFrame([features])[bundle["columns"]].to_numpy()
    if not np.isfinite(X).all():
        raise HTTPException(422, "Signals produced invalid features (e.g. a flat channel).")

    wear = max(float(bundle["model"].predict(X)[0]), 0.0)  # wear can't be negative
    q = bundle["q"]
    return {
        "wear_um": round(wear, 1),
        "lower_um": round(max(wear - q, 0.0), 1),
        "upper_um": round(wear + q, 1),
        "confidence": 1 - bundle["alpha"],
        "note": "Estimate of current flank wear for this cut. Calibrated on 3 tools; not a forecast.",
    }