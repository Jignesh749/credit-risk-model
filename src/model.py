"""Model pipeline: one-hot encoding + XGBoost, with a logistic-regression baseline."""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import NUMERIC


def _preprocessor(categorical):
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]
    )


def baseline_pipeline(categorical) -> Pipeline:
    return Pipeline(
        [
            ("prep", _preprocessor(categorical)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def xgb_pipeline(categorical, scale_pos_weight: float = 7 / 3) -> Pipeline:
    return Pipeline(
        [
            ("prep", _preprocessor(categorical)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="auc",
                    random_state=42,
                ),
            ),
        ]
    )
