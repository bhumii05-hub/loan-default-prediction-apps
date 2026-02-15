from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET_COLUMN = "not.fully.paid"


def get_default_data_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "loan_data.csv"


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path else get_default_data_path()
    df = pd.read_csv(data_path).dropna()
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")
    return df


def load_data(path: str | Path | None = None):
    df = load_raw_data(path)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
