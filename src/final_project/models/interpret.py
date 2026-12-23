import pandas as pd
from sklearn.inspection import permutation_importance

from config import RANDOM_SEED


def permutation_importance_table(model, X, y, n_repeats=10):
    """AUC drop when each input column is shuffled, measured on (X, y)."""
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats,
                               random_state=RANDOM_SEED, n_jobs=-1)
    return (pd.DataFrame({"importance": r.importances_mean, "std": r.importances_std},
                         index=X.columns)
              .sort_values("importance", ascending=False))


def native_importance_table(model, input_cols):
    """CatBoost's own importance, summed back from one-hot columns to original columns."""
    names = model.named_steps["prep"].get_feature_names_out()      # e.g. "cat__workclass_Private"
    values = model.named_steps["clf"].get_feature_importance()
    by_length = sorted(input_cols, key=len, reverse=True)          # "age_group" before "age"

    def original(name):
        stripped = name.split("__", 1)[1]
        return next((c for c in by_length if stripped.startswith(c)), stripped)

    return (pd.Series(values, index=[original(n) for n in names])
              .groupby(level=0).sum()
              .sort_values(ascending=False)
              .rename("importance"))