"""Uji Benford's Law ala auditor (kerangka Nigrini).

Pakai MAD (Mean Absolute Deviation), bukan chi-square: di data jutaan baris,
chi-square hampir selalu menolak walau penyimpangannya kecil sekali.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EXPECTED_FIRST = pd.Series(np.log10(1 + 1 / np.arange(1, 10)), index=range(1, 10))
EXPECTED_FIRST_TWO = pd.Series(np.log10(1 + 1 / np.arange(10, 100)), index=range(10, 100))

# Batas kesesuaian MAD menurut Nigrini (2012)
NIGRINI_MAD = {
    "first": [(0.006, "close"), (0.012, "acceptable"), (0.015, "marginal")],
    "first_two": [(0.0012, "close"), (0.0018, "acceptable"), (0.0022, "marginal")],
}
CONFORMING = {"close", "acceptable", "marginal"}


def _expected(test: str) -> pd.Series:
    if test == "first":
        return EXPECTED_FIRST
    if test == "first_two":
        return EXPECTED_FIRST_TWO
    raise ValueError("test harus 'first' atau 'first_two'")


def leading_digits(values, n: int = 1) -> np.ndarray:
    """Ambil n digit pertama dari angka positif. 0.0532 -> 5 (n=1) atau 53 (n=2)."""
    x = np.asarray(values, dtype=float)
    x = x[x > 0]
    power = np.floor(np.log10(x)) - (n - 1)
    return np.floor(x / 10.0**power).astype(int)


def digit_distribution(values, test: str = "first", min_amount: float = 1.0) -> pd.Series:
    """Proporsi tiap digit pertama yang teramati, diurutkan seperti distribusi harapan."""
    x = np.asarray(values, dtype=float)
    x = x[x >= min_amount]
    n = 1 if test == "first" else 2
    digits = leading_digits(x, n)
    obs = pd.Series(digits).value_counts(normalize=True)
    return obs.reindex(_expected(test).index, fill_value=0.0)


def mad(observed: pd.Series, expected: pd.Series) -> float:
    return float(np.mean(np.abs(observed - expected)))


def conformity(mad_value: float, test: str = "first") -> str:
    for limit, label in NIGRINI_MAD[test]:
        if mad_value <= limit:
            return label
    return "nonconformity"


def benford_test(values, test: str = "first", min_amount: float = 1.0) -> dict:
    """Uji satu kumpulan angka. Kembalikan n, MAD, label kesesuaian, dan tabel per digit."""
    expected = _expected(test)
    observed = digit_distribution(values, test, min_amount)
    n = int((np.asarray(values, dtype=float) >= min_amount).sum())
    m = mad(observed, expected)
    table = pd.DataFrame({"observed": observed, "expected": expected})
    table["diff"] = table["observed"] - table["expected"]
    return {"test": test, "n": n, "mad": m, "conformity": conformity(m, test), "table": table}


def group_mad(
    df: pd.DataFrame,
    group_col: str,
    amount_col: str = "amt",
    test: str = "first",
    min_amount: float = 1.0,
    min_group_size: int = 100,
) -> pd.DataFrame:
    """MAD per kelompok (kartu, merchant, kategori). Kelompok kecil dilewati karena tidak stabil."""
    rows = []
    for key, g in df.groupby(group_col, observed=True):
        vals = g[amount_col].to_numpy()
        n = int((vals >= min_amount).sum())
        if n < min_group_size:
            continue
        res = benford_test(vals, test, min_amount)
        rows.append({group_col: key, "n": n, "mad": res["mad"], "conformity": res["conformity"]})
    return pd.DataFrame(rows).sort_values("mad", ascending=False).reset_index(drop=True)


def digit_surprise(values, min_amount: float = 1.0) -> np.ndarray:
    """Sinyal per transaksi: seberapa 'langka' dua digit pertamanya menurut Benford.

    Nilainya -log(peluang harapan). Angka berawalan 9x lebih mengejutkan dari 1x.
    Nominal di bawah min_amount diberi NaN.
    """
    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan)
    mask = x >= min_amount
    d = leading_digits(x[mask], 2)
    out[mask] = -np.log(EXPECTED_FIRST_TWO.reindex(d).to_numpy())
    return out
