"""Evaluasi berbasis anggaran review: apa isi k transaksi teratas yang diperiksa auditor."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _top_idx(score, k: int) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="stable")
    return order[: min(k, len(score))]


def precision_at_k(y, score, k: int) -> float:
    y = np.asarray(y)
    return float(y[_top_idx(score, k)].mean())


def recall_at_k(y, score, k: int) -> float:
    y = np.asarray(y)
    total = y.sum()
    return float(y[_top_idx(score, k)].sum() / total) if total else float("nan")


def lift_at_k(y, score, k: int) -> float:
    """Berapa kali lebih baik dari sampel acak berukuran k."""
    base = float(np.asarray(y).mean())
    return precision_at_k(y, score, k) / base if base else float("nan")


def category_coverage_at_k(y, score, categories, k: int) -> float:
    """Dari kategori yang punya fraud, berapa persen yang fraud-nya ikut masuk top-k."""
    y = np.asarray(y)
    cat = np.asarray(categories)
    with_fraud = set(cat[y == 1])
    if not with_fraud:
        return float("nan")
    idx = _top_idx(score, k)
    caught = set(cat[idx][y[idx] == 1])
    return len(caught) / len(with_fraud)


def topk_table(y, scores: dict, ks, categories=None) -> pd.DataFrame:
    """Tabel panjang: satu baris per (metode, k)."""
    rows = []
    for name, s in scores.items():
        for k in ks:
            row = {
                "method": name,
                "k": k,
                "precision": precision_at_k(y, s, k),
                "recall": recall_at_k(y, s, k),
                "lift": lift_at_k(y, s, k),
            }
            if categories is not None:
                row["category_coverage"] = category_coverage_at_k(y, s, categories, k)
            rows.append(row)
    return pd.DataFrame(rows)


def random_scores(n: int, seed: int = 42) -> np.ndarray:
    """Pembanding batas bawah: urutan acak."""
    return np.random.default_rng(seed).random(n)
