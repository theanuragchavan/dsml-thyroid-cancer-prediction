# Thyroid Cancer: Treatment Response & Recurrence Prediction

Predicting two clinical outcomes for differentiated thyroid cancer patients — **treatment response** (4-class) and **recurrence** (binary) — from a [public Kaggle clinical dataset](https://www.kaggle.com/datasets/aneevinay/thyroid-cancer-recurrence-dataset), using systematic feature selection and a multi-model comparison framework.

> Group coursework project (COMP4030 Data Science & Machine Learning, MSc AI, University of Nottingham) — **Group 34**: Anurag Chavan, Rahul Ravi, Samson Kondackal Sajan, Ryan Thomas. This repo contains the shared analysis notebook, code, results, and visualisations. The full written report, literature review, and individual reflections are submitted coursework and are not included here.

## What this does

| Stage | Method |
|-------|--------|
| EDA | Label encoding, correlation analysis, class-imbalance check, missing-value audit |
| Feature selection | Recursive Feature Elimination (RFE via Logistic Regression) **and** chi-square filter (`SelectKBest`), tested at n ∈ {3, 5, 7, 9} features |
| Modelling | Random Forest, SVC, MLP (+ Logistic Regression for recurrence) |
| Validation | 5-fold cross-validation for model selection, then 10 independent train/test runs per configuration to average out randomness |
| Anti-overfitting check | Each result is only reported as valid if test accuracy exceeds the CV accuracy (`final_auc` columns in `resp.xlsx` / `rec.xlsx`) |

Two independent target variables are modelled, each by removing the other from the feature set (EDA showed `Response` and `Recurred` are highly correlated — including one as a feature would leak information about the other):

- **`Response`** — 4-class treatment response intensity
- **`Recurred`** — binary recurrence outcome

## Key results

**Treatment response** (best config: RFE feature selection, 7 features — `Age, Gender, Pathology, Risk, T, N, M`):

| Model | Test Accuracy | Weighted AUC (OvR) |
|-------|---------------|---------------------|
| **Random Forest** | **71.4%** | **0.836** |
| SVC | 69.8% | 0.781 |
| MLP | 67.8% | 0.822 |

**Recurrence** (best config: chi-square feature selection, 7 features — `Gender, Focality, Risk, T, N, M, Stage`):

| Model | Test Accuracy | AUC |
|-------|---------------|-----|
| **Logistic Regression** | **90.6%** | **0.948** |
| MLP | 90.1% | 0.946 |
| SVC | 88.5% | 0.947 |
| Random Forest | 88.3% | 0.945 |

Recurrence is reliably predictable from clinical staging fields alone (AUC > 0.94 across every model). Treatment response is a harder 4-class problem — Random Forest consistently outperformed SVC and MLP across all feature-selection configurations tested.

The full grid across both feature-selection methods × all four `n` values is in `resp.xlsx` and `rec.xlsx`.

## Repo structure

```
COMP4030_DSML_Joint_Notebook.ipynb   # Full analysis: EDA → feature selection → modelling → evaluation
filtered_thyroid_data.csv            # Source dataset (Kaggle, public)
correlation_matrix.png               # Feature correlation heatmap
distribution_of_age.png              # Age distribution
confusion_matrix_resp.png            # Confusion matrix, best response model
roc_rec.png                          # ROC curves, best recurrence model
resp.xlsx / rec.xlsx                 # Full experiment grid results (all fs_method × n combinations)
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook COMP4030_DSML_Joint_Notebook.ipynb
```

## Contributions

Per the notebook's section headers: EDA (Anurag Chavan, Rahul Ravi) · Feature Selection (Samson Kondackal Sajan, Ryan Thomas) · Predictive Modelling (all four).
