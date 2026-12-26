# Football Player Market Value Prediction

A time-aware machine learning project that estimates football players’ market values in euros using historical valuations, recent match performance, player profiles, club and league context, and transfer history.

Instead of predicting the full market value directly, the models learn the change in log market value since the previous valuation. The predicted change is then converted back into euros.

## Project highlights

- Built a historical modelling dataset with **187,797 valuation records** across **23,492 players**.
- Engineered **31 features** from player, valuation, appearance, club, league and transfer data.
- Compared **LightGBM, CatBoost and XGBoost** using chronological train, validation and test splits.
- Selected LightGBM using validation MAE on the log-change target.
- Evaluated the final model against a no-change baseline on held-out observations.
- Included learning curves, actual-versus-predicted plots, feature importance and error analysis by market value band.
- Exported the fitted model, feature schema and evaluation outputs.

## Problem definition

**Target:** Transfermarkt’s published market value for a player on a given valuation date. This is an estimate of worth, not the fee paid in a transfer.

**Unit of observation:** One player at one valuation date. A player may appear multiple times as their value is updated.

The model predicts the change from the previous valuation:

```text
target = log10(new_value) - log10(previous_value)
```

To reconstruct the predicted market value:

```text
predicted_value = previous_value * 10 ** predicted_change
```

This makes proportional changes comparable across players with different market values. For example, an increase from €1M to €2M has the same log change as an increase from €10M to €20M.

The project estimates value **at a valuation date**, using information dated before that day. It does not forecast value at a fixed future horizon, and it requires a previous valuation.

## Dataset

Source: [Football Data from Transfermarkt — Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)

The study covers valuations from January 2016 through June 12, 2026. Earlier valuation records are retained where available to construct historical features.

| Table | Purpose |
|---|---|
| `player_valuations` | Target values and valuation history |
| `players` | Player profile attributes |
| `appearances` | Minutes, goals, assists and match participation |
| `games` | Match results and club form |
| `transfers` | Transfer dates and history |
| `competitions` | Competition and league context |

The modelling population requires a previous valuation and at least one recorded match in the preceding 365 days. Only **38.6%** of valuation observations in the study period had a recorded match in that window, so results should not be generalized to all footballers.

## Methodology

### 1. Exploratory data analysis

- Examined valuation distributions and coverage over time.
- Checked missing values, duplicate rows and table-join coverage.
- Assessed the availability of previous valuations and recent match records.
- Excluded current profile fields such as current market value and current club when they could reveal information from after the valuation date.

### 2. Feature engineering

| Feature group | Examples |
|---|---|
| Player profile | Age, height, position, sub-position, preferred foot |
| Valuation history | Previous value, previous change, historical peak, time since previous valuation |
| Match performance | Matches and minutes over 6 and 12 months, goals and assists per 90 minutes, performance trends |
| Playing time | Minutes per match, share of available playing time |
| Club and league | League, club points per match, historical club and league value, relative player value |
| Transfers | Transfer count, time since last transfer, move since previous valuation |

Historical match and transfer features use records strictly before the valuation date. Club and league strength features use the previous calendar year.

Candidate features are retained if they have less than 50% missing values and more than one observed value in the training data. Numeric missing values are retained for the tree models, and missing categorical values are represented as `Unknown`.

### 3. Chronological evaluation

| Split | Valuation years | Rows | Purpose |
|---|---|---:|---|
| Training | 2016–2023 | 139,736 | Fit models |
| Validation | 2024 | 18,069 | Select model and number of trees |
| Test | 2025–2026 | 29,992 | Evaluate final model |

The selected model is refitted on 2016–2024 data before evaluation on the held-out test period. The test set is not used for model selection.

### 4. Model comparison

Three gradient-boosted tree models were trained:

- **LightGBM** — efficient gradient boosting for tabular data.
- **CatBoost** — gradient boosting with native categorical feature support.
- **XGBoost** — regularized gradient boosting for tabular data.

Models were compared using validation MAE on the log-change target, with early stopping and regularization. A **no-change baseline** simply predicts the previous market value.

## Results

### Validation comparison — 2024

| Model | MAE (€) | RMSE (€) | MAE (log10) | Median absolute % error |
|---|---:|---:|---:|---:|
| **LightGBM** | **665,407** | **1,626,777** | **0.0682** | **10.58%** |
| CatBoost | 674,497 | 1,655,455 | 0.0688 | 10.69% |
| XGBoost | 693,795 | 1,740,370 | 0.0698 | 11.36% |
| No-change baseline | 874,760 | 2,224,384 | 0.0942 | 16.67% |

LightGBM was selected because it achieved the lowest validation MAE on the log-change target. Its advantage over CatBoost was small.

### Final test results — 2025–2026

| Metric | LightGBM | No-change baseline |
|---|---:|---:|
| MAE (€) | **710,936** | 1,000,346 |
| Median absolute error (€) | **164,189** | 200,000 |
| RMSE (€) | **1,765,433** | 2,453,460 |
| Median absolute percentage error | **10.56%** | 16.67% |
| R² (log values) | **0.9776** | 0.9477 |
| MAE (log10) | **0.0682** | 0.0962 |
| RMSE (log10) | **0.1035** | 0.1582 |

**LightGBM reduced mean absolute error by 28.93%** compared with the no-change baseline on the same test observations.

Approximately half of the test observations had an absolute percentage error at or below 10.56%. The log-scale R² is not a percentage of correctly predicted players; the baseline also achieves a high R² because previous value is informative.

### Error analysis by market value

| Actual market value | Test observations | Mean absolute error | Median absolute error |
|---|---:|---:|---:|
| Below €0.5M | 7,383 | €51,078 | €32,591 |
| €0.5M–€2M | 8,554 | €161,523 | €105,474 |
| €2M–€10M | 9,507 | €707,322 | €439,914 |
| €10M–€50M | 4,131 | €2,457,376 | €1,766,562 |
| Above €50M | 417 | €6,445,301 | €4,699,718 |

Absolute errors increase with player value. Percentage errors by value band would help determine whether expensive players are also harder to predict proportionally.

### Actual vs predicted values

The notebook plots actual and predicted market values on logarithmic axes for the held-out test set. The diagonal represents a perfect prediction. Points above it indicate overestimation; points below it indicate underestimation.

### Feature importance

The most influential features by LightGBM gain importance include:

| Feature | Relative importance |
|---|---:|
| League | 8.37% |
| Age | 7.72% |
| Days since previous valuation | 7.33% |
| Minutes played in the last 6 months | 7.11% |
| Days since last match | 6.88% |

Importance describes the fitted model's use of features, not causal effects.

## Learning curves

The notebook plots training and validation MAE in log-change units as trees are added. LightGBM and CatBoost selected 2,998 and 2,999 trees respectively, close to the 3,000-round limit; XGBoost selected 1,326.

The similar validation and test log MAE is encouraging, but it does not prove the absence of overfitting. Further time-based validation and inspection of the learning curves would strengthen the assessment.

## Getting started

### Requirements

- Python 3
- Jupyter Notebook or Kaggle Notebooks
- pandas, NumPy, scikit-learn
- LightGBM, CatBoost, XGBoost
- Matplotlib, joblib

### Run the project

1. Clone this repository and open the project directory.
2. Install the dependencies:

   ```bash
   pip install pandas numpy scikit-learn lightgbm catboost xgboost matplotlib joblib notebook
   ```

3. Download the dataset from Kaggle and update the input paths in the notebook.
4. Open the notebook and run the cells in order.
5. The final stage exports the selected model, feature schema and evaluation outputs, and demonstrates inference on held-out observations.

## Project structure

```text
.
├── README.md
├── notebooks/
│   └── football-player-market-value-prediction.ipynb
└── models/
    └── best_market_value_model.joblib
```

The layout above is suggested. The notebook exports its artifacts to `/kaggle/working` when run on Kaggle. The dataset and trained model can be stored separately from the source code.

## Limitations and next steps

- Match coverage limits the population represented by the model.
- The model requires a previous valuation and does not estimate values for players without one.
- The task estimates a valuation at a given date, rather than forecasting a fixed number of months ahead.
- Transfermarkt valuations are estimates, not actual transaction prices.
- Future work includes error analysis by position, age, league and value band; SHAP-based explanations; additional chronological validation periods; and a reusable inference pipeline.

## Acknowledgments

The dataset is provided by [davidcariboo on Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores) and is based on Transfermarkt data. Refer to the dataset page for its terms and documentation.
