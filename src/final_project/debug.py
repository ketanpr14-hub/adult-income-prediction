import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import DATA_PROCESSED, RANDOM_SEED, TARGET_COLUMN
from features.build import feature_engineer, get_column_types
from models.train import MODELS, make_pipeline

train = pd.read_parquet(DATA_PROCESSED / "train.parquet")
X = feature_engineer(train.drop(columns=TARGET_COLUMN))
y = train[TARGET_COLUMN]
num_cols, cat_cols = get_column_types(X)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
pipe = make_pipeline(MODELS["logreg"], num_cols, cat_cols)

scores = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", error_score="raise")
print(scores["test_score"])