from pathlib import Path
import pickle
from functools import lru_cache

import pandas as pd

FEATURE_COLUMNS = [
    "credit.policy",
    "purpose",
    "int.rate",
    "installment",
    "log.annual.inc",
    "dti",
    "fico",
    "days.with.cr.line",
    "revol.bal",
    "revol.util",
    "inq.last.6mths",
    "delinq.2yrs",
    "pub.rec",
]

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.pkl"


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. Run 'python -m src.train_model' first."
        )
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def _to_dataframe(data) -> pd.DataFrame:
    if isinstance(data, dict):
        row = {col: data[col] for col in FEATURE_COLUMNS}
        return pd.DataFrame([row])

    if isinstance(data, list) and len(data) == len(FEATURE_COLUMNS):
        return pd.DataFrame([data], columns=FEATURE_COLUMNS)

    raise ValueError(
        f"Expected a dict with keys {FEATURE_COLUMNS} or a list of {len(FEATURE_COLUMNS)} values."
    )


def predict_customer(data):
    frame = _to_dataframe(data)
    model = _load_model()
    result = model.predict(frame)[0]
    return "High Risk Customer" if result == 1 else "Safe Customer"


def model_exists() -> bool:
    return MODEL_PATH.exists()
