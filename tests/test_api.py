"""Tests for the wear prediction API, using fake signals (no real data needed)."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_machining.api import CHANNELS, app

client = TestClient(app)


def fake_cut(n_samples=4096, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n_samples, 7)), columns=CHANNELS)


def upload(df):
    data = df.to_csv(index=False).encode()
    return client.post("/predict", files={"file": ("cut.csv", data, "text/csv")})


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_valid_interval():
    response = upload(fake_cut())
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["lower_um"] <= body["wear_um"] <= body["upper_um"]
    assert body["confidence"] == pytest.approx(0.9)


def test_missing_channel_is_rejected():
    response = upload(fake_cut().drop(columns="A_z"))
    assert response.status_code == 422
    assert "A_z" in response.json()["detail"]


def test_too_few_samples_is_rejected():
    response = upload(fake_cut(n_samples=100))
    assert response.status_code == 422

    

def test_home_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Tool wear check" in response.text
    assert "/predict" in response.text
