# Income Prediction on the UCI Adult Dataset

Advanced Machine Learning final project (ESSEC & CentraleSupélec, MSc DSBA).
Predicts whether annual income exceeds $50K. Logistic regression, linear SVM,
random forest, LDA and QDA are implemented from scratch in NumPy; XGBoost,
LightGBM and CatBoost are used from their libraries.

**Result:** CatBoost, test AUC 0.933 (0.927 on the external `adult.test` set).

## Setup
    python -m venv .venv
    .venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

Download `adult.data` and `adult.test` from the
[UCI repository](https://archive.ics.uci.edu/dataset/2/adult) into `data/adult/`.

## Run
From `src/final_project`:

    python main.py prep       # clean and split
    python main.py compare    # cross-validated model comparison
    python main.py tune       # hyperparameter search for the boosters
    python main.py evaluate   # threshold tuning + test-set evaluation
    python main.py external   # evaluation on adult.test

## Structure
    src/final_project/
      dataprep/   loading and cleaning
      features/   feature engineering and preprocessing pipeline
      models/     NumPy models, training, tuning, evaluation
    notebooks/    EDA and results
    reports/      result tables