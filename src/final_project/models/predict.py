import json
import joblib
import numpy as np
import pandas as pd

from config import MODELS_DIR
from features.build import feature_engineer

FINAL_MODEL = "cb"


def load_model():
    model = joblib.load(MODELS_DIR / f"{FINAL_MODEL}_tuned.joblib")
    with open(MODELS_DIR / f"{FINAL_MODEL}_threshold.json") as f:
        threshold = json.load(f)["threshold"]
    return model, threshold


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """df: raw rows with the same columns as the training data (no target needed)."""
    model, threshold = load_model()
    X = feature_engineer(df)
    prob = model.predict_proba(X)[:, 1]
    return pd.DataFrame({"prob_over_50k": prob,
                         "prediction": (prob >= threshold).astype(int)},
                        index=df.index)