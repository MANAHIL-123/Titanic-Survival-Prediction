# Titanic Survival Prediction

A machine learning project that predicts whether a Titanic passenger survived,
using Logistic Regression and Random Forest.

## Dataset
Titanic dataset loaded from seaborn (891 passengers).
Target: `survived` (0 = did not survive, 1 = survived).

## Features Used
`pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`

## Data Preparation
- Filled missing `age` values with the median
- Filled missing `embarked` values with the most frequent value (mode)
- Dropped `deck` (about 77% of values were missing)
- Dropped `alive` because it is a direct copy of the target (data leakage)
- Converted `sex` and `embarked` to numeric columns with `pd.get_dummies`

## Models
- Logistic Regression
- Random Forest (100 trees)

## Results

| Model | Single split (80/20) | 5-fold cross-validation |
|---|---|---|
| Logistic Regression | 79.9% | 79.1% |
| Random Forest | 81.0% | 81.3% |

Baseline (predicting that nobody survived): 61.6%

Both models perform well above the baseline. Random Forest is slightly better,
but the difference is small (about 2%).

## Tech
Python, Pandas, scikit-learn, seaborn

## How to Run
```
pip install pandas scikit-learn seaborn
python Titanic_ML.py
```
