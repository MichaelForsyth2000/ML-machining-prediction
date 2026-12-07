"""The static page's JavaScript must give the same features and wear as the Python API."""

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_machining.api import CHANNELS, app
from ml_machining.features import cut_features

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_web_demo", REPO_ROOT / "scripts" / "build_web_demo.py")
build_web_demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_web_demo)

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def fake_signals(seed, n_samples=6000):
    """Tooth-pass harmonics plus noise, with a different mix per channel."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples)
    data = {}
    for channel in CHANNELS:
        tone = rng.uniform(0.5, 3) * np.sin(2 * np.pi * t / rng.uniform(20, 60))
        data[channel] = rng.uniform(-5, 5) + tone + rng.normal(scale=rng.uniform(0.2, 2), size=n_samples)
    return pd.DataFrame(data)


def run_js(code):
    """Run the page's script plus some code in Node and return the printed JSON."""
    script = build_web_demo.script_block().removeprefix("<script>\n").removesuffix("</script>\n")
    result = subprocess.run(["node", "-e", script + code], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_page_is_built_from_the_api_page():
    page = build_web_demo.build_page()
    assert "predictWear(text)" in page
    assert 'fetch("/predict"' not in page
    assert "Tool wear check" in page


@needs_node
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_js_features_match_python(tmp_path, seed):
    signals = fake_signals(seed)
    path = tmp_path / "cut.csv"
    signals.to_csv(path, index=False)
    js = run_js(f"""
        const text = require("fs").readFileSync({json.dumps(str(path))}, "utf8");
        console.log(JSON.stringify(cutFeatures(parseCsv(text))));""")
    python = cut_features(signals[CHANNELS])
    assert js.keys() == python.keys()
    for name, value in python.items():
        assert js[name] == pytest.approx(value, rel=1e-9, abs=1e-12), name


@needs_node
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_js_prediction_matches_api(tmp_path, seed):
    path = tmp_path / "cut.csv"
    fake_signals(seed).to_csv(path, index=False)
    js = run_js(f"""
        const text = require("fs").readFileSync({json.dumps(str(path))}, "utf8");
        console.log(JSON.stringify(predictWear(text)));""")
    with open(path, "rb") as f:
        api = TestClient(app).post("/predict", files={"file": ("cut.csv", f, "text/csv")}).json()
    assert js == api


def test_published_page_is_up_to_date():
    """docs/wear-check/index.html must be rebuilt after changing the page or the model."""
    published = (REPO_ROOT / "docs" / "wear-check" / "index.html").read_text(encoding="utf-8")
    assert published == build_web_demo.build_page(), "Run: python3 scripts/build_web_demo.py"
