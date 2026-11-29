# Ames (Iowa) House Price Prediction

Predicting house sale prices from the Ames Housing dataset. The project started as the Kaggle *Intro to Machine Learning* exercise (a Random Forest on 7 features) and was then extended into a **baseline vs. improved model comparison** evaluated with 5-fold cross-validation.

## Results (5-fold cross-validation, 1,460 houses)

| Model | MAE | RMSE | RMSLE |
|---|---|---|---|
| Baseline: Random Forest, 7 numeric features | $22,697 | $34,727 | 0.184 |
| Improved: Gradient Boosting, all 79 features | **$15,523** | **$26,479** | **0.127** |

The improved model reduces the mean absolute error by about **32%**. RMSLE is the metric used by the Kaggle competition; the numbers above are cross-validation scores on `train.csv`, not a leaderboard score.

## What changed between the two models
- **All features instead of 7:** the baseline only used `LotArea`, `YearBuilt`, `1stFlrSF`, `2ndFlrSF`, `FullBath`, `BedroomAbvGr` and `TotRmsAbvGrd`.
- **Missing values:** numeric columns are filled with the median; in categorical columns a missing value usually means "not present" (for example no garage), so it becomes its own `"None"` category.
- **Encoding:** categorical columns are one-hot encoded inside a scikit-learn `Pipeline`, so nothing is learned from the validation folds.
- **Log-transformed target:** prices are right-skewed, so the model is trained on `log(price)` and predictions are converted back (`TransformedTargetRegressor`).
- **Model:** `HistGradientBoostingRegressor` instead of a default Random Forest.

## Run it
```bash
git clone https://github.com/ceydailbilgi/iowa-house-prices.git
cd iowa-house-prices
pip install -r requirements.txt
python train.py        # prints the comparison and writes results.json
```

## Notes and limitations
- The gradient-boosting hyperparameters were chosen by looking at cross-validation scores on the same data, so the improved score is slightly optimistic. A final check on a separate test set was not done (the competition's test labels are not public).
- No feature engineering beyond the preprocessing above (for example no combined area or age features).

## Data
`train.csv` is the training file of the Kaggle competition [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). The dataset is the Ames Housing data compiled by Dean De Cock.
