import json
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import CV_FOLDS, MODELS_DIR, RANDOM_SEED, TARGET_COLUMN, DATA_TEST_RAW
from features.build import feature_engineer
from models.evaluate import evaluate

from dataprep.load import load_raw
from dataprep.preprocess import clean_data
from models.predict import load_model, predict

FINAL_MODEL = "cb" # This model had the highest cross-validated AUC, so it will be evaluated on the test set and external untouched set.

""" This file is responsible for evaluating the best-performing model on the out-of-sample set, and an additional external test that has 
never been seen by the models. """

# CatBoost doesn't output classes, but probabilities. In this case, if the probability is greater than the threshold, then the prediction 
# is ">50K" (so class 1).
# So, this function finds the threshold which maximizes the f1 score for CatBoost.
def best_f1_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    i = np.argmax(f1[:-1])          # last precision/recall pair has no threshold
    return thresholds[i], f1[i]


def run_evaluation(train, test):
    model = joblib.load(MODELS_DIR / f"{FINAL_MODEL}_tuned.joblib")

    X_train = feature_engineer(train.drop(columns=TARGET_COLUMN))
    y_train = train[TARGET_COLUMN]
    X_test = feature_engineer(test.drop(columns=TARGET_COLUMN))
    y_test = test[TARGET_COLUMN]

    # Out-of-fold probabilities: each training row is predicted by a model that never saw it
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    oof_prob = cross_val_predict(clone(model), X_train, y_train, cv=cv,
                                 method="predict_proba", n_jobs=-1)[:, 1]
    threshold, cv_f1 = best_f1_threshold(y_train, oof_prob)
    print(f"Best threshold (CV): {threshold:.3f}, CV F1 {cv_f1:.4f}")

    # Test set: used once, at the very end
    test_prob = model.predict_proba(X_test)[:, 1]
    results = {
        "default_0.5": evaluate(y_test, test_prob, threshold=0.5), # Here, the results between the default 0.5 threshold and the f1-maximizing tuned threshold are compared
        "tuned": evaluate(y_test, test_prob, threshold=threshold),
    }

    with open(MODELS_DIR / f"{FINAL_MODEL}_threshold.json", "w") as f:
        json.dump({"threshold": float(threshold)}, f)
    return results


def run_external_test():
    """Score the untouched adult.test file with the final model and its threshold."""
    df = clean_data(load_raw(DATA_TEST_RAW, skiprows=1))   # strips spaces, "?"→NaN, ">50K." → 1
    y = df[TARGET_COLUMN]
    preds = predict(df.drop(columns=TARGET_COLUMN))

    _, threshold = load_model()
    metrics = evaluate(y, preds["prob_over_50k"], threshold=threshold)
    print(f"adult.test: {len(df):,} rows, threshold {threshold:.3f}")
    return metrics, preds