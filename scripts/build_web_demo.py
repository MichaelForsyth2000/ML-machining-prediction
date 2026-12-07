"""Build a static version of the wear check page that runs entirely in the browser.

Usage:
    python3 scripts/build_web_demo.py

Writes docs/wear-check/index.html, which GitHub Pages can serve for free. It
is the same page as the API's, but instead of sending the file to /predict it
computes the 98 features and the Ridge prediction in JavaScript, so the
uploaded file never leaves the visitor's computer. The model is a standard
scaler plus Ridge regression, so it is exported as plain numbers. The
features are a line-by-line port of features.py; tests/test_web_demo.py checks
the two give the same answer.
"""

import json
from pathlib import Path

import joblib

from ml_machining.api import CHANNELS, MIN_SAMPLES, MODEL_PATH
from ml_machining.features import BANDS
from ml_machining.web_page import PAGE_HTML

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "docs" / "wear-check" / "index.html"
NOTE = "Estimate of current flank wear for this cut. Calibrated on 3 tools; not a forecast."

# JavaScript port of features.py (time_features, freq_features, cut_features)
FEATURES_JS = r"""
function mean(x) { let s = 0; for (const v of x) s += v; return s / x.length; }

function timeFeatures(x) {
  const n = x.length, m = mean(x);
  let s2 = 0, s3 = 0, s4 = 0, sq = 0, peak = 0, lo = Infinity, hi = -Infinity;
  for (const v of x) {
    const d = v - m;
    s2 += d * d; s3 += d * d * d; s4 += d * d * d * d; sq += v * v;
    peak = Math.max(peak, Math.abs(v)); lo = Math.min(lo, v); hi = Math.max(hi, v);
  }
  const m2 = s2 / n, rms = Math.sqrt(sq / n);
  return {
    mean: m, std: Math.sqrt(m2), rms: rms, peak: peak, p2p: hi - lo,
    crest: peak / rms,
    skew: (s3 / n) / Math.pow(m2, 1.5),          // scipy.stats.skew (biased)
    kurtosis: (s4 / n) / (m2 * m2) - 3,           // scipy.stats.kurtosis (Fisher, biased)
  };
}

function fftPower(re, im) {  // in-place radix-2 FFT, returns |X|^2
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
        const a = i + k, b = a + len / 2;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
  return re.map((r, k) => r * r + im[k] * im[k]);
}

// scipy.signal.welch(x - mean, fs=1, nperseg=1024): periodic Hann window, 50%
// overlap, constant detrend per segment, one-sided. Absolute scaling cancels
// in every feature, so only relative power is computed.
function welch(x, nperseg = 1024) {
  const step = nperseg / 2, nseg = Math.floor((x.length - nperseg) / step) + 1;
  const win = Array.from({ length: nperseg }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nperseg));
  const nfreq = nperseg / 2 + 1, psd = new Array(nfreq).fill(0);
  for (let s = 0; s < nseg; s++) {
    const seg = x.slice(s * step, s * step + nperseg), m = mean(seg);
    const re = seg.map((v, i) => (v - m) * win[i]), im = new Array(nperseg).fill(0);
    const p = fftPower(re, im);
    for (let k = 0; k < nfreq; k++) psd[k] += p[k];
  }
  for (let k = 1; k < nfreq - 1; k++) psd[k] *= 2;  // one-sided doubling, not DC or Nyquist
  const freqs = Array.from({ length: nfreq }, (_, k) => k / nperseg);
  return [freqs, psd];
}

function freqFeatures(x) {
  const m = mean(x);
  const [freqs, psd] = welch(x.map((v) => v - m));
  let total = 0, weighted = 0, best = 0;
  for (let k = 0; k < psd.length; k++) {
    total += psd[k]; weighted += freqs[k] * psd[k];
    if (psd[k] > psd[best]) best = k;
  }
  const out = { centroid: weighted / total, dominant_freq: freqs[best] };
  BANDS.forEach(([low, high], i) => {
    let s = 0;
    for (let k = 0; k < psd.length; k++) if (freqs[k] >= low && freqs[k] < high) s += psd[k];
    out["band" + (i + 1)] = s / total;
  });
  return out;
}

function cutFeatures(signals) {  // signals: {channel: array}
  const features = {};
  for (const ch of CHANNELS) {
    const both = { ...timeFeatures(signals[ch]), ...freqFeatures(signals[ch]) };
    for (const [name, value] of Object.entries(both)) features[ch + "_" + name] = value;
  }
  return features;
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const header = lines[0].split(",").map((h) => h.trim().replace(/^"|"$/g, ""));
  const missing = CHANNELS.filter((c) => !header.includes(c));
  if (missing.length) throw new Error("Missing columns: " + missing.join(", "));
  const cols = CHANNELS.map((c) => header.indexOf(c));
  const signals = Object.fromEntries(CHANNELS.map((c) => [c, []]));
  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(",");
    CHANNELS.forEach((c, j) => signals[c].push(Number(parts[cols[j]])));
  }
  const n = signals[CHANNELS[0]].length;
  if (n < MIN_SAMPLES) throw new Error("Need at least " + MIN_SAMPLES + " samples, got " + n + ".");
  return signals;
}

function predictWear(text) {  // same answer as the API's /predict
  const features = cutFeatures(parseCsv(text));
  let wear = MODEL.intercept;
  MODEL.columns.forEach((c, i) => {
    wear += MODEL.coef[i] * (features[c] - MODEL.mean[i]) / MODEL.scale[i];
  });
  if (!Number.isFinite(wear)) throw new Error("Signals produced invalid features (e.g. a flat channel).");
  wear = Math.max(wear, 0);
  const r = (v) => Math.round(v * 10) / 10;
  return { wear_um: r(wear), lower_um: r(Math.max(wear - MODEL.q, 0)), upper_um: r(wear + MODEL.q),
           confidence: 1 - MODEL.alpha, note: NOTE };
}
"""


def model_json():
    """The scaler and Ridge numbers, enough to reproduce the prediction exactly."""
    bundle = joblib.load(MODEL_PATH)
    scaler, ridge = bundle["model"].named_steps.values()
    return {
        "columns": list(bundle["columns"]),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": ridge.coef_.tolist(),
        "intercept": float(ridge.intercept_),
        "q": bundle["q"],
        "alpha": bundle["alpha"],
    }


def script_block():
    """The constants and functions the static page needs, as one <script>."""
    return (
        "<script>\n"
        f"const MODEL = {json.dumps(model_json())};\n"
        f"const CHANNELS = {json.dumps(CHANNELS)};\n"
        f"const MIN_SAMPLES = {MIN_SAMPLES};\n"
        f"const BANDS = {json.dumps(BANDS)};\n"
        f"const NOTE = {json.dumps(NOTE)};\n"
        f"{FEATURES_JS}</script>\n"
    )


def build_page():
    """The API page with its server call swapped for the in-browser prediction."""
    server_call = """    const body = new FormData();
    body.append("file", chosen);
    const res = await fetch("/predict", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The file was rejected.");
    show(data);"""
    local_call = """    const text = await chosen.text();
    await new Promise((done) => setTimeout(done, 0));  // let the button text update first
    show(predictWear(text));"""
    api_docs = """Developers: see the
  <a href="/docs">API docs</a>."""
    static_note = """Your file is processed in your browser and never uploaded. To run it as
  an API, see the repo."""
    for old in (server_call, api_docs):
        if PAGE_HTML.count(old) != 1:
            raise RuntimeError("web_page.py changed; update build_web_demo.py to match")
    page = PAGE_HTML.replace(server_call, local_call).replace(api_docs, static_note)
    return page.replace("<script>\nconst $", script_block() + "<script>\nconst $", 1)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_page(), encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
