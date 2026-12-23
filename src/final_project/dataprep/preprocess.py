import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RANDOM_SEED, TEST_SPLIT_SIZE, TARGET_COLUMN, DATA_PROCESSED

''' This file runs the whole preprocess pipelines. It strips any special characters or whitespace, encodes the target column as binary if income > 50k,
 and performs the train/test split. '''


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Strip whitespace from all text columns, and turn Adult's "?" into real NaN
    obj_cols = df.select_dtypes("object").columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())
    df = df.replace("?", np.nan)

    # Binary target: 1 if >50K (handles the trailing "." in the test file)
    df[TARGET_COLUMN] = (df[TARGET_COLUMN].str.rstrip(".") == ">50K").astype(int)

    df = df.drop_duplicates()
    return df


def split(df: pd.DataFrame):
    return train_test_split(
        df,
        test_size=TEST_SPLIT_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[TARGET_COLUMN],
    )


def run(df: pd.DataFrame):
    df = clean_data(df)
    train, test = split(df)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    train.to_parquet(DATA_PROCESSED / "train.parquet")
    test.to_parquet(DATA_PROCESSED / "test.parquet")
    return train, test