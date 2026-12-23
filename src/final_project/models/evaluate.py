import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

""" This file is responsible for the evaluation of models on the training data. """

def get_scores(model, X):
    """ Probability of class 1 if the model has one, otherwise its decision score f(x). In this case positive means class 1, negative
    means class 0. """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1], True
    return model.decision_function(X), False



def evaluate(y_true, y_score, is_proba=True, threshold=None):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if threshold is None:
        threshold = 0.5 if is_proba else 0.0      # SVM: class 1 when score >= 0
    y_pred = (y_score >= threshold).astype(int)

    metrics = {
        "auc": roc_auc_score(y_true, y_score),    # works with any score, not only probabilities
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }
    if is_proba: # RMSE and MAE can only be computed with probabilities, since they measure the distance between probabilities and 0/1
        metrics["rmse"] = np.sqrt(mean_squared_error(y_true, y_score))
        metrics["mae"] = mean_absolute_error(y_true, y_score)
    return metrics

