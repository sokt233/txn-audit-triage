"""Memuat dataset Credit Card Transactions Fraud Detection (Kaggle, kartik2112)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

USECOLS = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "city", "state",
    "lat", "long", "city_pop", "job", "dob", "trans_num", "unix_time",
    "merch_lat", "merch_long", "is_fraud",
]


def load_raw(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=USECOLS,
        nrows=nrows,
        dtype={"category": "category", "state": "category", "merchant": "category", "is_fraud": "int8"},
    )
    df["ts"] = pd.to_datetime(df.pop("trans_date_trans_time"))
    df["dob"] = pd.to_datetime(df["dob"])
    df["merchant"] = df["merchant"].astype(str).str.removeprefix("fraud_").astype("category")
    return df


def load_train_test(cfg: dict, nrows: int | None = None) -> pd.DataFrame:
    """Gabungkan train dan test dengan kolom split, diurutkan menurut waktu."""
    tr = load_raw(cfg["paths"]["raw_train"], nrows).assign(split="train")
    te = load_raw(cfg["paths"]["raw_test"], nrows).assign(split="test")
    df = pd.concat([tr, te], ignore_index=True)
    for c in ("category", "state", "merchant"):
        df[c] = df[c].astype("category")
    return df.sort_values("ts", kind="stable").reset_index(drop=True)


def save(df: pd.DataFrame, name: str, cfg: dict) -> Path:
    out = Path(cfg["paths"]["processed"]) / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def load(name: str, cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(Path(cfg["paths"]["processed"]) / f"{name}.parquet")
