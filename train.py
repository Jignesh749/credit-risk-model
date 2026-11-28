"""Train, evaluate and save the credit risk model.

Usage:  python train.py
Outputs: models/credit_model.joblib, reports/metrics.json, reports/*.png
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import (
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split

from src.data import load_data, split_features
from src.model import baseline_pipeline, xgb_pipeline

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def expected_cost(y_true, proba, threshold, fn_cost=5, fp_cost=1):
    """German Credit cost matrix: approving a bad borrower costs 5x rejecting a good one."""
    pred = (proba >= threshold).astype(int)
    fn = ((pred == 0) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    return fn * fn_cost + fp * fp_cost


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    df = load_data()
    X, y, categorical = split_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, pipe in {
        "logistic_regression": baseline_pipeline(categorical),
        "xgboost": xgb_pipeline(categorical),
    }.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_roc_auc_mean": round(float(scores.mean()), 3),
            "cv_roc_auc_std": round(float(scores.std()), 3),
            "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 3),
            "test_pr_auc": round(float(average_precision_score(y_test, proba)), 3),
        }
        if name == "xgboost":
            model, test_proba = pipe, proba

    # Pick the approval threshold that minimises business cost, using out-of-fold
    # predictions on the training set so the test set stays untouched
    train_proba = cross_val_predict(
        xgb_pipeline(categorical), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = [expected_cost(y_train.values, train_proba, t) for t in thresholds]
    best_t = float(thresholds[int(np.argmin(costs))])
    results["xgboost"]["cost_optimal_threshold"] = round(best_t, 2)
    results["xgboost"]["test_cost_at_threshold"] = int(expected_cost(y_test.values, test_proba, best_t))
    results["xgboost"]["test_cost_at_0.5"] = int(expected_cost(y_test.values, test_proba, 0.5))

    print(json.dumps(results, indent=2))
    print(classification_report(y_test, (test_proba >= best_t).astype(int), target_names=["good", "default"]))
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))

    # ROC curve
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, test_proba, name="XGBoost", ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_title("Test ROC curve")
    fig.tight_layout()
    fig.savefig(REPORTS / "roc_curve.png", dpi=120)

    # SHAP global importance
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    X_test_t = prep.transform(X_test)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_t)
    plt.figure()
    shap.summary_plot(shap_values, X_test_t, feature_names=names, show=False, max_display=12)
    plt.tight_layout()
    plt.savefig(REPORTS / "shap_summary.png", dpi=120, bbox_inches="tight")

    joblib.dump({"model": model, "threshold": best_t, "categorical": categorical}, MODELS / "credit_model.joblib")
    print(f"Saved model to {MODELS / 'credit_model.joblib'}")


if __name__ == "__main__":
    main()
