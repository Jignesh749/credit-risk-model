"""Load the German Credit dataset (1,000 loan applicants, 20 features)."""
from pathlib import Path

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "german_credit.csv"

NUMERIC = [
    "duration", "amount", "installment_rate", "present_residence",
    "age", "number_credits", "people_liable",
]
TARGET = "default"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Return the dataset with a binary `default` column (1 = bad credit)."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(path, index=False)
    df = pd.read_csv(path)
    df[TARGET] = (df.pop("credit_risk") == 0).astype(int)
    return df


def split_features(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    categorical = [c for c in X.columns if c not in NUMERIC]
    return X, y, categorical
