import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

import sys
sys.path.append(os.path.abspath('./src'))
from preprocessing import load_train_data, run_preproc


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


DROP_COLS = ['name_1', 'name_2', 'street', 'post_code']
TARGET_COL = 'target'


def train_model(
    train_csv: Path,
    model_path: Path,
    features_path: Path,
    test_size: float,
    random_state: int,
    iterations: int,
    learning_rate: float,
    depth: int,
):
    """Offline training script.

    Notes:
    - This is NOT used by the Docker inference service.
    - It exists to reproduce how ./models/my_catboost.cbm is obtained.
    - It uses the SAME preprocessing code as inference (run_preproc).
    """

    if not train_csv.exists():
        raise FileNotFoundError(f"Train file not found: {train_csv}")

    logger.info("Reading raw train csv: %s", train_csv)
    raw = pd.read_csv(train_csv)

    if TARGET_COL not in raw.columns:
        raise ValueError(f"'{TARGET_COL}' column is missing in {train_csv}")

    raw = raw.drop(columns=DROP_COLS, errors='ignore')

    y = raw[TARGET_COL].astype(int)
    X_raw = raw.drop(columns=[TARGET_COL])

    logger.info("Preparing train artifacts using load_train_data()...")
    train_art = load_train_data()

    logger.info("Running preprocessing for training features...")
    X = run_preproc(train_art, X_raw)

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    cat_feature_indices = [X.columns.get_loc(c) for c in cat_cols]
    if cat_cols:
        logger.info("Detected %d categorical features: %s", len(cat_cols), cat_cols)
    else:
        logger.info("No categorical (non-numeric) features detected.")

    features_path.parent.mkdir(parents=True, exist_ok=True)
    with open(features_path, 'w', encoding='utf-8') as f:
        json.dump(list(X.columns), f, ensure_ascii=False, indent=2)
    logger.info("Saved feature list to: %s", features_path)


    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info("Training CatBoost (CPU) ...")
    model = CatBoostClassifier(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        loss_function='Logloss',
        eval_metric='AUC',
        random_seed=random_state,
        verbose=200,
        task_type='CPU',
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_valid, y_valid),
        use_best_model=True,
        cat_features=cat_feature_indices,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    logger.info("Saved model to: %s", model_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CatBoost model and save to ./models")
    p.add_argument(
        "--train_csv",
        type=str,
        default="./train_data/train.csv",
        help="Path to train.csv (default: ./train_data/train.csv)",
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="./models/catboost.cbm",
        help="Where to save trained model (default: ./models/my_catboost.cbm)",
    )
    p.add_argument(
        "--features_path",
        type=str,
        default="./models/features.json",
        help="Where to save feature list used for training (default: ./models/features.json)",
    )
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--depth", type=int, default=6)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    train_model(
        train_csv=Path(args.train_csv),
        model_path=Path(args.model_path),
        features_path=Path(args.features_path),
        test_size=args.test_size,
        random_state=args.random_state,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
    )
