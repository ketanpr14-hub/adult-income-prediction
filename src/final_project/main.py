import argparse
import pandas as pd

from config import DATA_PROCESSED, REPORTS_DIR
from dataprep.load import load_raw
from dataprep.preprocess import run as preprocess
from models.train import MODELS, compare_models
from models.tune import tune_model
from models.final_evaluation import run_evaluation, run_external_test

import joblib
from config import MODELS_DIR


SHORTLIST = ["xgb", "lgbm", "cb"]


def load_splits():
    """Read the saved train/test files. If they don't exist yet, create them."""
    train_path = DATA_PROCESSED / "train.parquet"
    test_path = DATA_PROCESSED / "test.parquet"
    if not train_path.exists():
        return preprocess(load_raw())
    return pd.read_parquet(train_path), pd.read_parquet(test_path)


def main(stage: str):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if stage in ("prep", "all"):
        train, test = preprocess(load_raw())
        print(f"Train: {len(train):,} | Test: {len(test):,}")
    else:
        train, test = load_splits()

    if stage in ("compare", "all"):
        comparison = compare_models(train, MODELS)
        print(comparison.round(4))
        comparison.round(4).to_csv(REPORTS_DIR / "model_comparison.csv",
                                   index_label="model")

    if stage in ("tune", "all"):
        searches = {name: tune_model(name, train) for name in SHORTLIST}
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for name, s in searches.items():
            joblib.dump(s.best_estimator_, MODELS_DIR / f"{name}_tuned.joblib")
        tuned = pd.DataFrame({
            name: {"best_cv_auc": s.best_score_, **s.best_params_}
            for name, s in searches.items()
        }).T
        print(tuned)
        tuned.to_csv(REPORTS_DIR / "tuning_results.csv", index_label="model")

    if stage in ("evaluate", "all"):
        results = run_evaluation(train, test)
        table = pd.DataFrame(results).T.round(4)
        print(table)
        table.to_csv(REPORTS_DIR / "test_results.csv", index_label="threshold")

    if stage in ("external", "all"):
        metrics, preds = run_external_test()
        print(pd.Series(metrics).round(4))
        pd.Series(metrics).round(4).to_csv(REPORTS_DIR / "adult_test_results.csv", header=["value"])
        preds.to_csv(REPORTS_DIR / "adult_test_predictions.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["prep", "compare", "tune", "evaluate", "external", "all"])
    args = parser.parse_args()
    main(args.stage)