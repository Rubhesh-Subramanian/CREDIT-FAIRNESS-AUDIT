"""Data: the public German Credit dataset (UCI / OpenML "credit-g", 1,000 applicants).

Sensitive attributes are derived for auditing only and are NOT used as model inputs:
  * sex, from the combined `personal_status` field
  * age_group: under 25 vs 25 and over
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSITIVE = ["sex", "age_group"]
TARGET = "good_credit"
# Excluded from model inputs: they encode the sensitive attributes directly
DROP_FROM_FEATURES = ["personal_status", "age", *SENSITIVE, TARGET]


def _derive(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex"] = np.where(out["personal_status"].astype(str).str.startswith("female"), "female", "male")
    out["age_group"] = np.where(out["age"].astype(float) < 25, "under_25", "25_plus")
    return out


def load_german_credit() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    df = fetch_openml("credit-g", version=1, as_frame=True, parser="auto").frame
    df[TARGET] = (df.pop("class") == "good").astype(int)
    return _derive(df)


def make_synthetic(n: int = 3000, bias: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """Credit-like data where a proxy feature (`years_at_address`) correlates with age,
    and historical labels are biased against under-25s by `bias` (log-odds)."""
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 70, n)
    female = rng.random(n) < 0.35
    income = rng.normal(2500, 700, n) + (age - 19) * 15
    years_at_address = np.clip((age - 18) / 4 + rng.normal(0, 2, n), 0, None).round()
    duration = rng.integers(6, 60, n)
    amount = rng.gamma(2, 1500, n)
    logit = 0.0008 * (income - 2500) - 0.02 * (duration - 24) - 0.0001 * (amount - 3000) + 0.9
    logit = logit - bias * (age < 25)
    good = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "duration": duration, "credit_amount": amount.round(), "income": income.round(),
        "years_at_address": years_at_address,
        "purpose": rng.choice(["car", "furniture", "education", "business"], n),
        "age": age,
        "personal_status": np.where(female, "female div/dep/mar", "male single"),
        TARGET: good,
    })
    return _derive(df)


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in DROP_FROM_FEATURES if c in df.columns])
