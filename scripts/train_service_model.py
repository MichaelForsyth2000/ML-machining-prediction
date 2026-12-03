"""Train the wear model on all 300 cuts and save it, with its 90% interval width, for the API."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from ml_machining.conformal import conformal_quantile
from ml_machining.models import get_models

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = REPO_ROOT / "data" / "processed" / "hmotp_features.csv"
MODEL_PATH = REPO_ROOT / "models" / "wear_model.joblib"
ALPHA = 0.1  # 90% intervals


def main():
    table = pd.read_csv(FEATURES_PATH)
    model, columns = get_models(table)["Ridge"]
    X = table[columns].to_numpy()
    y = table["wear_mean"].to_numpy()
    groups = table["tool"].to_numpy()

    # Errors as if each tool were brand new, to size an honest interval
    loto_pred = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=groups)
    q = conformal_quantile(y - loto_pred, ALPHA)

    model.fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "columns": columns, "q": float(q), "alpha": ALPHA,
         "trained_on": "HMoTP tools T01-T03, 300 cuts"},
        MODEL_PATH,
    )
    print(f"Saved {MODEL_PATH}")
    print(f"Interval: prediction ± {q:.1f} µm ({1 - ALPHA:.0%})")


if __name__ == "__main__":
    main()

    