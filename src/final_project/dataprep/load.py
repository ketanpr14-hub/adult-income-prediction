import pandas as pd
from config import COLUMNS, DATA_RAW, MISSING_VALUE

""" This file is simply used to load the raw data files (raw.data or adult.test)"""

def load_raw(path=DATA_RAW, skiprows=0) -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLUMNS, skiprows=skiprows,
                       na_values=MISSING_VALUE, skipinitialspace=True)