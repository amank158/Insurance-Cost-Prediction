Insurance cost prediction (regression) on 1,337 records using age, sex, BMI, children, smoker and region. Includes EDA, an engineered obese_smoker feature, 6 models compared with 5-fold CV, and a tuned SVR (CV R² 0.847, test R² 0.927). Python, scikit-learn, XGBoost.

# Insurance Cost Prediction_

Regression project that predicts the medical insurance charges billed to a person from their age, sex, BMI, number of children, smoking status and region. A model like this helps an insurer set fair and safe premiums.

![Python](https://img.shields.io/badge/Python-3.x-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green)

## Overview

- **Problem type:** regression (the target `charges` is a continuous value in US dollars)
- **Final model:** tuned Support Vector Regressor (SVR) inside a scikit-learn `Pipeline`
- **Explainable alternative:** Linear Regression (almost as accurate, with readable dollar-per-feature coefficients)

**Sections in the notebook**
1. Setup and domain analysis of the columns
2. Exploratory data analysis (EDA)
3. Preprocessing and feature engineering
4. Model training, tuning and comparison
5. Model comparison report
6. Final model, error analysis, coefficients and a prediction function
7. Extra experiments (feature and target-transform checks)
8. Report on challenges faced
9. Conclusion and limitations

## Dataset

- 1,338 rows and 7 columns, 1,337 after removing 1 duplicate row; no missing values
- Input features: `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- Target: `charges`

| Column | Description |
|---|---|
| `age` | Age of the main beneficiary (18 to 64) |
| `sex` | `female` or `male` |
| `bmi` | Body Mass Index (30 or above is obese) |
| `children` | Number of dependents covered |
| `smoker` | `yes` or `no` |
| `region` | `northeast`, `northwest`, `southeast` or `southwest` |
| `charges` | Medical cost billed by the insurer (target) |

Note: the project brief also mentions coverage type and amount, but these columns are not in the CSV, so the model uses only the 6 input columns above.

## Key EDA Findings

- `charges` is strongly right-skewed. About 10% of values are outliers, almost all of them smokers. They are real cases, so they were kept.
- **Smoking is the biggest cost driver**: a typical smoker is charged about 4.7 times more than a typical non-smoker.
- **BMI matters mainly for smokers**: obesity roughly doubles the median charge for smokers but barely changes it for non-smokers.
- `sex`, `region` and `children` have only a weak effect.

## Methodology

- **Cleaning:** removed the duplicate row.
- **Feature engineering:** `smoker` mapped to 0/1, plus a new `obese_smoker` feature (smoker and BMI ≥ 30) that captures the smoking-obesity interaction.
- **Checks:** correlation heatmap and VIF (no multicollinearity problem).
- **Pipeline:** `StandardScaler` for `age`, `bmi`, `children`; `OneHotEncoder(drop='first')` for `sex`, `region`; binary columns passed through.
- **Split:** 80/20 train/test, stratified on `smoker` (20.5% smokers in both sets).
- **Validation:** 5-fold cross-validation on the training data; the test set is used only once at the end.
- **Tuning:** `RandomizedSearchCV` (20 iterations) for SVR, Random Forest, Gradient Boosting and XGBoost.
- **Metrics:** R², MAE and RMSE, with RMSE as the main selection metric.

## Models Compared

| Model | CV R² | CV MAE | CV RMSE | Test R² |
|---|---:|---:|---:|---:|
| **SVR (tuned)** | **0.847** | **$2,186** | **$4,643** | 0.927 |
| Linear Regression | 0.843 | $2,704 | $4,703 | 0.917 |
| Ridge | 0.843 | $2,710 | $4,703 | 0.917 |
| XGBoost (tuned) | 0.843 | $2,717 | $4,706 | 0.920 |
| Gradient Boosting (tuned) | 0.842 | $2,731 | $4,713 | 0.921 |
| Random Forest (tuned) | 0.841 | $2,724 | $4,727 | 0.922 |

## Results

- **Final model (tuned SVR):** test R² 0.927, test MAE about $1,585, test RMSE about $3,243.
- Tuning fixed overfitting in the tree models and rescued SVR (CV R² from -0.106 with default settings to 0.847).
- Test scores are higher than CV scores for every model, because this particular test split is easier than average. CV is the more reliable estimate.
- **Biggest errors:** all 10 largest errors are under-predictions, mostly non-smokers with unexplained high charges (likely due to missing medical history).
- **What drives the price (Linear Regression):** smoking adds about $13,300, being an obese smoker adds about $19,800 more, each year of age about $258, and each child about $615.

## Extra Experiments

- **`obese_smoker` feature:** raises Linear Regression CV R² from 0.722 to 0.843 and does not hurt tree models, so it was kept.
- **Log transform of `charges`:** made Linear Regression much worse (CV R² 0.472), so charges stayed in dollars.

## Usage

```bash
pip install -r requirements.txt
jupyter notebook Insurance_cost_prediction_.ipynb
```

Predict charges for a new customer with the saved model:

```python
import joblib
loaded_model = joblib.load('insurance_cost_model.joblib')

# predict_charges() and prepare_features() are defined in the notebook
predict_charges(age=45, sex='male', bmi=33.0, children=2, smoker='yes', region='southeast')
```

`predict_charges()` takes raw values like the original CSV, validates `sex`, `smoker` and `region`, applies the same feature engineering, and returns the predicted charge in dollars.

## Project Structure

```
├── Data/
│   └── datasets_13720_18513_insurance(1).csv
├── Insurance_cost_prediction_.ipynb
├── insurance_cost_model.joblib
├── requirements.txt
└── README.md
```

## Business Recommendations

- Use the model to place customers into risk tiers and guide premium pricing.
- Obese smokers are the highest-risk group, so wellness and quit-smoking programs aimed at them could reduce future claims.
- Have a human underwriter review cases where the model may under-price, especially non-smokers with risk factors that are not in the data.

## Limitations

- Small dataset (1,337 rows) from a single US source, so results may not carry over to other markets.
- Missing information: medical history, past claims, coverage type and coverage amount.
- About 5% of test customers have an error above $5,000, always as under-predictions.
- SVR predicts about $950 above the actual charge for a typical customer, which acts as a safety margin but means customers would pay slightly more.
- Medical costs change over time, so the model should be retrained regularly.

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels, SciPy, matplotlib, seaborn, joblib
