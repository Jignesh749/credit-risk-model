# Credit Risk Model: Loan Default Prediction with Explainable AI

Predicts whether a loan applicant will default, explains every decision with SHAP, and picks an approval threshold that minimises business cost rather than just maximising accuracy.

![ROC curve](reports/roc_curve.png)

## Why this project

Banks care about two things a plain accuracy score ignores:

1. **Asymmetric cost.** Approving a borrower who defaults costs far more than rejecting a good one. The German Credit cost matrix puts this at 5 : 1.
2. **Explainability.** Lenders must be able to say *why* an applicant was declined.

This project handles both.

## Dataset

[German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) (UCI): 1,000 applicants, 20 features (checking account status, loan duration, credit history, purpose, amount, savings, employment, age and more). 30% defaulted. `train.py` downloads it automatically.

## Approach

| Step | What I did |
|---|---|
| Preprocessing | `ColumnTransformer`: scaling for numeric features, one-hot encoding for categorical ones, all inside one scikit-learn `Pipeline` so there is no leakage |
| Baseline | Logistic regression with balanced class weights |
| Main model | XGBoost (300 shallow trees, `scale_pos_weight` for class imbalance) |
| Validation | Stratified 5-fold cross-validation on the training set, plus a held-out 20% test set |
| Threshold | Chose the cut-off that minimises 5×(missed defaults) + 1×(rejected good customers), using out-of-fold predictions so the test set stays untouched |
| Explainability | SHAP TreeExplainer for global feature importance and per-applicant explanations |

## Results (held-out test set, 200 applicants)

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Logistic regression | 0.769 ± 0.053 | 0.806 | 0.633 |
| **XGBoost** | **0.796 ± 0.036** | 0.791 | 0.631 |

XGBoost is more stable across folds, and the two models are close on this small test set.

**Business impact:** at the cost-optimal threshold (0.15), XGBoost catches **92% of defaulters** and cuts expected cost from 138 to **116** units versus the default 0.5 threshold (−16%). The trade-off is that more good applicants are sent to manual review, which the cost matrix says is worth it.

![SHAP summary](reports/shap_summary.png)

Checking-account status, loan duration and credit amount drive most predictions, which matches lending intuition.

## Interactive app

```bash
streamlit run app.py
```

Enter an applicant's details in the sidebar to get their probability of default, an approve or review decision, and the top factors behind the score.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py      # downloads data, trains, writes reports/ and models/
pytest -q            # quick tests
streamlit run app.py
```

## Project structure

```
├── src/
│   ├── data.py      # download + load the dataset
│   └── model.py     # preprocessing + model pipelines
├── train.py         # training, evaluation, threshold tuning, SHAP plots
├── app.py           # Streamlit scoring app
├── tests/           # pytest checks
└── reports/         # metrics.json, ROC curve, SHAP summary
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · SHAP · Matplotlib · Streamlit · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
