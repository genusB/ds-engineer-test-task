"""Train the regression model and save it to disk.

The exploratory analysis (notebooks/eda.ipynb) shows that the target depends on
two of the 53 features only: it is the square of feature "6" plus feature "7".
The model is therefore a linear regression on those two terms. Its coefficients
are still learned from the data, and cross-validation checks the relationship on
rows the model has not seen.

Usage:
    python train.py
    python train.py --train-path data/train.csv --model-path models/model.joblib
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_PATH = PROJECT_DIR / "data" / "train.csv"
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "model.joblib"

TARGET = "target"
SQUARED_FEATURE = "6"
LINEAR_FEATURE = "7"
RANDOM_STATE = 42


def build_model() -> Pipeline:
    """Return an untrained pipeline that takes the raw feature table as input.

    The feature engineering is part of the pipeline, so predict.py applies
    exactly the same steps. All other columns are dropped.
    """
    features = ColumnTransformer(
        [
            ("squared", FunctionTransformer(np.square), [SQUARED_FEATURE]),
            ("linear", "passthrough", [LINEAR_FEATURE]),
        ]
    )
    return Pipeline([("features", features), ("regression", LinearRegression())])


def cross_validated_rmse(model, X: pd.DataFrame, y: pd.Series, n_folds: int) -> np.ndarray:
    """Return the RMSE of ``model`` on each of ``n_folds`` shuffled folds."""
    folds = KFold(n_folds, shuffle=True, random_state=RANDOM_STATE)
    return -cross_val_score(model, X, y, cv=folds, scoring="neg_root_mean_squared_error")


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Train the regression model.")
    parser.add_argument(
        "--train-path", type=Path, default=DEFAULT_TRAIN_PATH, help="CSV with features and target"
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="where to save the model"
    )
    parser.add_argument("--folds", type=int, default=5, help="number of cross-validation folds")
    return parser.parse_args()


def main() -> None:
    """Cross-validate the model, fit it on all rows and save it."""
    args = parse_args()
    if not args.train_path.is_file():
        raise SystemExit(f"Training data not found: {args.train_path}")

    data = pd.read_csv(args.train_path)
    if TARGET not in data.columns:
        raise SystemExit(f'{args.train_path} has no "{TARGET}" column')
    X, y = data.drop(columns=TARGET), data[TARGET]
    print(f"Loaded {len(X)} rows with {X.shape[1]} features")

    baseline_rmse = cross_validated_rmse(DummyRegressor(), X, y, args.folds)
    print(f"Mean baseline, {args.folds}-fold RMSE: {baseline_rmse.mean():.4f}")

    model = build_model()
    model_rmse = cross_validated_rmse(model, X, y, args.folds)
    print(f"Model, {args.folds}-fold RMSE: {model_rmse.mean():.3e} (worst fold {model_rmse.max():.3e})")

    model.fit(X, y)
    regression = model.named_steps["regression"]
    squared_coef, linear_coef = regression.coef_
    print(
        f"Fitted: target = {squared_coef:.6f} * x{SQUARED_FEATURE}^2 "
        f"+ {linear_coef:.6f} * x{LINEAR_FEATURE} (intercept {regression.intercept_:.1e})"
    )

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_path)
    print(f"Saved model to {args.model_path}")


if __name__ == "__main__":
    main()
