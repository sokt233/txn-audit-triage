"""Gabungkan beberapa skor jadi satu skor risiko dengan rata-rata peringkat (tanpa ambang berlabel)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_normalize(score) -> np.ndarray:
    """Ubah skor apa pun jadi persentil 0..1, supaya skala tiap detektor setara."""
    return pd.Series(np.asarray(score, dtype=float)).rank(pct=True, method="average").to_numpy()


def combine(scores: dict, weights: dict | None = None) -> np.ndarray:
    names = list(scores)
    w = np.array([1.0 if weights is None else weights.get(n, 1.0) for n in names])
    ranks = np.vstack([rank_normalize(scores[n]) for n in names])
    return (w[:, None] * ranks).sum(axis=0) / w.sum()


def top_k(df: pd.DataFrame, score_col: str, k: int) -> pd.DataFrame:
    return df.sort_values(score_col, ascending=False, kind="stable").head(k)
