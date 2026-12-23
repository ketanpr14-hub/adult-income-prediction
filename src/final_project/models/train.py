# Direct library imports
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from config import RANDOM_SEED as SEED
import time
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import RANDOM_SEED as SEED, TARGET_COLUMN, CV_FOLDS
from features.build import feature_engineer, get_column_types, build_preprocessor

# Manually-built models
from models.lda_qda import GaussianDiscriminant
from models.linear_classifiers import NumpyLogisticRegression, NumpyLinearSVM
from models.random_forest import NumpyRandomForest

MODELS = {
    "dummy": DummyClassifier(strategy="prior"),
    "logreg": NumpyLogisticRegression(learning_rate=0.5, n_iter=5000),
    "lda": GaussianDiscriminant(shared_cov=True, reg_param=1e-3),
    "qda": GaussianDiscriminant(shared_cov=False, reg_param=1e-3),
    "svm": NumpyLinearSVM(C=100.0, learning_rate=0.001, n_iter=5000),
    "rf": NumpyRandomForest(n_trees=100, max_depth=8, max_features="sqrt", seed=0),
    "xgb": XGBClassifier(eval_metric="logloss", n_jobs=-1, random_state=SEED),
    "lgbm": LGBMClassifier(random_state=SEED, verbose=-1),
    "cb": CatBoostClassifier(random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=1)
}

def make_pipeline(model, num_cols, cat_cols):
    return Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", model),
    ])

def compare_models(train: pd.DataFrame, models: dict) -> pd.DataFrame:
    X = feature_engineer(train.drop(columns=TARGET_COLUMN))
    y = train[TARGET_COLUMN]
    num_cols, cat_cols = get_column_types(X)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}

    for name, model in models.items():
        pipe = make_pipeline(model, num_cols, cat_cols)
        start = time.perf_counter()
        scores = cross_validate(pipe, X, y, cv=cv,
                                scoring=["roc_auc", "f1"], n_jobs=-1)
        results[name] = {
            "auc_mean": scores["test_roc_auc"].mean(),
            "auc_std": scores["test_roc_auc"].std(),
            "f1_mean": scores["test_f1"].mean(),
            "time_s": time.perf_counter() - start,
        }
        print(f"{name}: AUC {results[name]['auc_mean']:.4f}")

    return pd.DataFrame(results).T.sort_values("auc_mean", ascending=False)


