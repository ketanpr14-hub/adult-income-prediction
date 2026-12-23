from pathlib import Path
import numpy as np

# --- Paths ---
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "adult" / "raw.data"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_TEST_RAW = ROOT / "data" / "adult" / "adult.test"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# --- Data ---
COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
TARGET_COLUMN = "income"
MISSING_VALUE = "?"

# --- Features ---
DROP_COLS = ["capital-gain", "capital-loss", "fnlwgt", "education"]
AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]

# --- Experiment ---
RANDOM_SEED = 42
TEST_SPLIT_SIZE = 0.2
CV_FOLDS = 5
PRIMARY_METRIC = "roc_auc"

# --- Highest cross-validated AUC on the train set ---
FINAL_MODEL = "cb"