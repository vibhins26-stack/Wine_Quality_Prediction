# Wine Quality Prediction

**CODTECH Internship — Task 1**

## Project details

- Intern ID: `ADD YOUR INTERN ID`
- Full name: Vaishnavi B
- Internship duration: `ADD NUMBER OF WEEKS`
- Project name: Wine Quality Prediction

## Project scope

Predict whether a wine is of good quality (quality score ≥ 6) from its physicochemical properties, and compare multiple machine learning models.

## Dataset

`winequality.csv` is a sample dataset with 3,000 rows using the same 11 features as the UCI Wine Quality dataset (fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free/total sulfur dioxide, density, pH, sulphates, alcohol) and a `quality` score. The sample data is synthetic; to use the real UCI/Kaggle file, replace `winequality.csv` with it (comma-separated, same column names).

## Methodology

1. Load data and check for missing values.
2. Create the target: good wine = quality ≥ 6.
3. Stratified 80/20 train-test split and feature scaling.
4. Train Logistic Regression, Random Forest and Gradient Boosting.
5. Evaluate with accuracy, F1-score and a confusion matrix; analyze feature importance.

## Results (sample data)

| Model | Accuracy | F1-score |
|-------|----------|----------|
| Gradient Boosting | 0.767 | 0.826 |
| Logistic Regression | 0.765 | 0.825 |
| Random Forest | 0.765 | 0.829 |

The most influential features are **alcohol**, **volatile acidity** and **sulphates**.

## Project structure

```
├── wine_quality_prediction.py
├── winequality.csv
├── requirements.txt
├── README.md
└── outputs/   (charts, model_comparison.csv, feature_importance.csv)
```

## How to run

```
pip install -r requirements.txt
python wine_quality_prediction.py
```

## Tools used

Python, pandas, matplotlib, scikit-learn
