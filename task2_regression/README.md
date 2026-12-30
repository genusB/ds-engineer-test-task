# Regression on tabular data

Predicts `target` from 53 anonymized features. The metric is RMSE.

## Result

The analysis shows that the target depends on two features only:

```
target = (feature 6)² + feature 7
```

This holds on all 90,000 training rows, up to floating-point rounding. The model is a linear regression on these two terms, and it learns both coefficients (1 and 1) from the data.

| Model | Holdout RMSE |
|---|---|
| Mean of the target | 29 |
| Linear regression on the raw features | 29 |
| Gradient boosting on the raw features | 0.022 |
| Linear regression on (feature 6)² and feature 7 | about 1e-13 |

The hidden test set has no target column, so the RMSE on it is not known. Its features follow the same distributions as the training set.

## Files

| Path | Content |
|---|---|
| `notebooks/eda.ipynb` | Exploratory data analysis and model comparison |
| `train.py` | Cross-validates the model, trains it on all rows and saves it |
| `predict.py` | Predicts the target for a CSV file |
| `models/model.joblib` | Trained model |
| `predictions/predictions.csv` | Predictions for `hidden_test.csv`: one `target` column, same row order |

## Setup

Python 3.12 or newer is required. Run all commands from this folder.

1. Create and activate a virtual environment:

   ```
   python -m venv .venv
   .venv\Scripts\activate         # Windows
   source .venv/bin/activate      # Linux and macOS
   ```

2. Install the packages:

   ```
   pip install -r requirements.txt
   ```

3. Put `train.csv` and `hidden_test.csv` into a folder named `data` here. They are not in the repository because of their size.

## Usage

```
python train.py
python predict.py
```

Both scripts use the paths above by default. Other paths can be given as options, which `--help` lists:

```
python train.py --train-path data/train.csv --model-path models/model.joblib --folds 5
python predict.py --input-path data/hidden_test.csv --model-path models/model.joblib --output-path predictions/predictions.csv
```
