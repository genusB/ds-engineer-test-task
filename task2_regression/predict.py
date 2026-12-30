import argparse
from pathlib import Path

import joblib
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_PATH = PROJECT_DIR / "data" / "hidden_test.csv"
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "model.joblib"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "predictions" / "predictions.csv"

TARGET = "target"


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Predict the target with a trained model.")
    parser.add_argument(
        "--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="CSV with the features"
    )
    parser.add_argument(
        "--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="model saved by train.py"
    )
    parser.add_argument(
        "--output-path", type=Path, default=DEFAULT_OUTPUT_PATH, help="where to save predictions"
    )
    return parser.parse_args()


def main() -> None:
    """Load the model and the data, then write the predictions."""
    args = parse_args()
    if not args.model_path.is_file():
        raise SystemExit(f"Model not found: {args.model_path}. Run train.py first.")
    if not args.input_path.is_file():
        raise SystemExit(f"Input data not found: {args.input_path}")

    model = joblib.load(args.model_path)
    features = pd.read_csv(args.input_path)

    missing = [name for name in model.feature_names_in_ if name not in features.columns]
    if missing:
        raise SystemExit(f"{args.input_path} lacks these feature columns: {', '.join(missing)}")

    predictions = pd.DataFrame({TARGET: model.predict(features)})

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_path, index=False)
    print(f"Saved {len(predictions)} predictions to {args.output_path}")


if __name__ == "__main__":
    main()
