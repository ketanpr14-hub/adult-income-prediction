import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

""" This file is responsuble for building additional cross-variables, identifying column types, and the scaling/encoding process
for the appropriate columns. For numeric columns, the median is used to fill in missing values, and the most frequent value is used
for categorical columns. Numeric columns are also standardized to have mean zero and unit variance. """

DROP_COLS = ["capital-gain", "capital-loss", "fnlwgt", "education"]

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Capital
    df["has_capital_gain"] = (df["capital-gain"] > 0).astype(int)
    df["has_capital_loss"] = (df["capital-loss"] > 0).astype(int)
    net = df["capital-gain"] - df["capital-loss"]
    df["net_capital_log"] = np.sign(net) * np.log1p(np.abs(net))  # signed log: handles negatives

    # Education
    df["has_degree"] = (df["education-num"] >= 13).astype(int)    # Bachelors+
    df["postgrad"] = (df["education-num"] >= 14).astype(int)      # Masters+
    df["edu_x_hours"] = df["education-num"] * df["hours-per-week"]

    # Age
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=False) # Binning ages... are ages 50 and 52 significantly different from each other?

    return df.drop(columns=DROP_COLS)


def get_column_types(df: pd.DataFrame):
    num_cols = df.select_dtypes("number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                         sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])