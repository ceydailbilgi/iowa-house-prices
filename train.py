"""Ames (Iowa) house prices: baseline model vs. improved model, compared with 5-fold cross-validation.

Usage:  python train.py
Output: results.json
Data:   train.csv from the Kaggle "House Prices - Advanced Regression Techniques" competition.
"""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 1
BASELINE_FEATURES = ["LotArea", "YearBuilt", "1stFlrSF", "2ndFlrSF",
                     "FullBath", "BedroomAbvGr", "TotRmsAbvGrd"]


def baseline_model() -> RandomForestRegressor:
    """The original course model: Random Forest on 7 hand-picked numeric features."""
    return RandomForestRegressor(random_state=SEED, n_jobs=-1)


def improved_model(X: pd.DataFrame) -> TransformedTargetRegressor:
    """All features, with imputation and one-hot encoding, gradient boosting on log(price)."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", Pipeline([
            # In this dataset a missing category usually means "feature not present" (e.g. no garage).
            ("impute", SimpleImputer(strategy="constant", fill_value="None")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])
    gbm = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=SEED)
    # Prices are right-skewed, so the model is trained on log(price) and converted back.
    return TransformedTargetRegressor(
        regressor=Pipeline([("preprocess", preprocessor), ("model", gbm)]),
        func=np.log1p, inverse_func=np.expm1)


def evaluate(name: str, model, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(model, X, y, cv=cv, n_jobs=-1, scoring={
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "rmsle": "neg_root_mean_squared_log_error",   # the Kaggle competition metric
    })
    result = {
        "model": name,
        "cv_mae": round(float(-scores["test_mae"].mean())),
        "cv_rmse": round(float(-scores["test_rmse"].mean())),
        "cv_rmsle": round(float(-scores["test_rmsle"].mean()), 4),
    }
    print(f"{name:28s} MAE ${result['cv_mae']:>7,}   RMSE ${result['cv_rmse']:>7,}   RMSLE {result['cv_rmsle']}")
    return result


def main() -> None:
    df = pd.read_csv("train.csv")
    y = df["SalePrice"]
    X_all = df.drop(columns=["SalePrice", "Id"])

    results = [
        evaluate("Baseline (RF, 7 features)", baseline_model(), df[BASELINE_FEATURES], y),
        evaluate("Improved (GBM, all features)", improved_model(X_all), X_all, y),
    ]
    gain = 1 - results[1]["cv_mae"] / results[0]["cv_mae"]
    print(f"MAE reduced by {gain:.0%}")

    with open("results.json", "w") as f:
        json.dump({"cv_folds": 5, "n_rows": len(df), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
