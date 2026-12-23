from scipy.stats import loguniform, randint, uniform
from features.build import feature_engineer, get_column_types
from config import TARGET_COLUMN, RANDOM_SEED as SEED, CV_FOLDS
from models.train import MODELS, make_pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold


PARAM_SPACES = {
    "xgb": {
        "clf__n_estimators": randint(200, 1500),
        "clf__learning_rate": loguniform(0.01, 0.2),
        "clf__max_depth": randint(3, 10),
        "clf__min_child_weight": randint(1, 10),
        "clf__subsample": uniform(0.6, 0.4),          # 0.6–1.0
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__reg_lambda": loguniform(1e-3, 10),
    },
    "lgbm": {
        "clf__n_estimators": randint(200, 1500),
        "clf__learning_rate": loguniform(0.01, 0.2),
        "clf__num_leaves": randint(15, 128),
        "clf__min_child_samples": randint(10, 100),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__subsample_freq": [1],                   # needed for subsample to take effect
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__reg_lambda": loguniform(1e-3, 10),
    },
    "cb": {
        "clf__iterations": randint(300, 1500),
        "clf__learning_rate": loguniform(0.01, 0.2),
        "clf__depth": randint(4, 10),
        "clf__l2_leaf_reg": loguniform(1, 10),
    },
}

def tune_model(name, train, n_iter=40):
    X = feature_engineer(train.drop(columns=TARGET_COLUMN))
    y = train[TARGET_COLUMN]
    num_cols, cat_cols = get_column_types(X)

    search = RandomizedSearchCV(
        make_pipeline(MODELS[name], num_cols, cat_cols),
        param_distributions=PARAM_SPACES[name],
        n_iter=n_iter,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X, y)
    print(f"{name}: best CV AUC {search.best_score_:.4f}")
    return search