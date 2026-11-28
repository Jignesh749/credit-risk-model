from src.data import load_data, split_features
from src.model import xgb_pipeline


def test_data_shape_and_target():
    df = load_data()
    assert len(df) == 1000
    assert set(df["default"].unique()) == {0, 1}
    assert df["default"].mean() == 0.3


def test_model_trains_and_predicts_probabilities():
    X, y, categorical = split_features(load_data())
    model = xgb_pipeline(categorical).fit(X.iloc[:800], y.iloc[:800])
    proba = model.predict_proba(X.iloc[800:])[:, 1]
    assert proba.shape == (200,)
    assert ((proba >= 0) & (proba <= 1)).all()
