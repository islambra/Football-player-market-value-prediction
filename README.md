# Football Player Market Value Prediction

A machine learning project that predicts football players’ market values in euros using historical valuations, match performance, player profiles, and club information.

Rather than predicting a player's full value directly, the models estimate the change in log market value since the previous valuation. The predicted change is then converted back into euros.

## Project highlights

- Built a historical, date-aware dataset from six Transfermarkt tables.
- Engineered features for player performance, valuation history, club strength, playing time, and transfers.
- Compared **CatBoost** and **LightGBM** using chronological train, validation, and test splits.
- Used early stopping, regularization, and learning curves to assess model fit.
- Evaluated predictions in euros and on a logarithmic scale.
- Saved the selected model and demonstrated how to generate predictions on held-out observations.

## Problem definition

**Target:** Transfermarkt's published market value for a player on a given valuation date. This is an estimate of worth, not the fee paid in a transfer.

**Unit of observation:** One player at one valuation date. A player may appear multiple times as their value is updated.

The model predicts the change from the previous valuation:

```text
target = log10(new_value) - log10(previous_value)
```

To reconstruct the predicted market value:

```text
predicted_value = previous_value * 10 ** predicted_change
```

This formulation makes proportional changes comparable across players with very different market values. For example, an increase from €1M to €2M has the same log change as an increase from €10M to €20M.

## Dataset

Source: [Football Data from Transfermarkt — Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores)

The study covers valuations from 2016 through June 2026.

| Table | Purpose |
|---|---|
| `player_valuations` | Target values and valuation history |
| `players` | Player profile attributes |
| `appearances` | Minutes, goals, assists, cards, and club appearances |
| `games` | Match results and club form |
| `transfers` | Transfer dates and fees |
| `competitions` | Competition types and league context |

The modeling population requires a previous valuation and at least one recorded match in the preceding 365 days. Results therefore apply to this covered population, not necessarily to all footballers.

## Methodology

### 1. Exploratory data analysis

- Examined valuation distributions and coverage over time.
- Checked missing values and whether tables could be joined.
- Assessed match coverage and excluded observations without sufficient history.
- Excluded current profile fields such as current market value and current club when they could reveal information from after the prediction date.

### 2. Feature engineering

| Feature group | Examples |
|---|---|
| Valuation history | Previous value, time since previous valuation |
| Player performance | Minutes, goals, assists, cards, recent performance trends |
| Player profile | Age, position, height, preferred foot |
| Club and league | Club form, estimated club strength, competition context |
| Transfers and playing share | Previous transfer fee, recent moves, share of club matches played |

Historical features use records dated strictly before the valuation date. Performance features summarize recent periods to capture both current form and changes over time.

Missing numeric values remain `NaN`; missing categorical values are represented as `Unknown`.

### 3. Chronological evaluation

| Split | Valuation years | Purpose |
|---|---|---|
| Training | 2016–2023 | Fit model parameters |
| Validation | 2024 | Select model and number of trees |
| Test | 2025–2026 | Evaluate the final model on later observations |

The selected model is retrained on the combined training and validation periods before final testing. The test period is not used for model selection.

### 4. Model comparison

Two gradient-boosted tree models were trained:

- **LightGBM:** An efficient gradient boosting framework for tabular data.
- **CatBoost:** A gradient boosting framework with native categorical feature support.

Both models were evaluated using validation MAE on the log-change target. Early stopping and regularization were used to limit overfitting.

## Results

### Validation comparison

| Metric | CatBoost | LightGBM |
|---|---:|---:|
| MAE (€) | **649,646** | 650,872 |
| RMSE (€) | **1,598,886** | 1,620,476 |
| MAE (log10) | **0.0670** | 0.0673 |
| R² (log values) | **0.9784** | 0.9779 |
| Median absolute percentage error | 10.40% | **10.32%** |

CatBoost was selected because it achieved the lower validation log MAE. The difference between the models was small.

### Final test results — CatBoost

| Metric | Result |
|---|---:|
| MAE (€) | €691,698 |
| Median absolute error (€) | €164,490 |
| RMSE (€) | €1,708,573 |
| Median absolute percentage error | 10.46% |
| MAE (log10) | 0.0670 |
| R² (log values) | 0.9787 |

The median absolute percentage error means that roughly half of test observations had an absolute percentage error at or below 10.46%. Log-scale R² measures fit on transformed market values; it is not a percentage of correctly predicted players.

Absolute errors increase with player value. The gap between mean and median euro error also indicates that some observations have substantially larger errors than others.

## Learning curves

The notebook plots training and validation MAE against the number of trees for both models. Validation error falls rapidly at first and then levels off. LightGBM continues reducing training error with a larger gap to validation; CatBoost shows a smaller gap.

The curves suggest diminishing returns from additional trees, rather than a sharp deterioration in validation performance.

## Getting started

### Requirements

- Python 3
- Jupyter Notebook or Kaggle Notebooks
- pandas, NumPy, scikit-learn
- CatBoost, LightGBM
- Matplotlib, joblib

### Run the project

1. Clone this repository and open the project directory.
2. Install the dependencies:

   ```bash
   pip install pandas numpy scikit-learn catboost lightgbm matplotlib joblib notebook
   ```

3. Download the dataset from Kaggle and update the input paths in the notebook.
4. Open the notebook and run the cells in order.
5. The final stage saves the selected model as `best_market_value_model.joblib` and demonstrates inference on test observations.

## Project structure

```text
.
├── README.md
├── notebooks/
│   └── football-player-market-value-prediction.ipynb
└── models/
    └── best_market_value_model.joblib
```

The layout above is suggested; the dataset and trained model can be stored separately from the source code.

## Limitations and next steps

- Only around 39% of valuation observations had a recorded match in the preceding year. Coverage may vary by league and player.
- Transfer fees are missing for many observations.
- A high log-value R² may partly reflect the predictive power of the previous valuation. A no-change baseline should be evaluated on the same test rows.
- Further work includes error analysis by position, age, league, and value band; SHAP-based interpretation; and validation across additional historical periods.

## Acknowledgments

The dataset is provided by [davidcariboo on Kaggle](https://www.kaggle.com/datasets/davidcariboo/player-scores) and is based on Transfermarkt data. Refer to the dataset page for its terms and documentation.