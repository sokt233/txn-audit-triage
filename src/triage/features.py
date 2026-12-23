"""Fitur perilaku per kartu. Semua fitur hanya melihat transaksi SEBELUMNYA (tanpa bocoran masa depan)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_HISTORY = 5   # transaksi sebelumnya yang dibutuhkan sebelum membandingkan dengan kebiasaan kartu
Z_CLIP = 20.0     # batas nilai z supaya kartu alasan tetap terbaca

FEATURE_COLS = [
    "log_amt",
    "hour",
    "is_weekend",
    "age_years",
    "dist_km",
    "log_secs_since_prev",
    "n_txn_1h",
    "n_txn_24h",
    "amt_vs_card_mean",
    "amt_z_card",
    "is_new_merchant",
    "is_new_category",
    "category_freq",
    "log_city_pop",
]


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _rolling_count(df: pd.DataFrame, window: str) -> pd.Series:
    """Jumlah transaksi kartu yang sama dalam jendela waktu sebelum transaksi ini.

    df harus sudah diurutkan per (cc_num, ts). Waktu dibandingkan sebagai datetime64
    langsung, jadi aman untuk satuan apa pun (ns di pandas 2, us di pandas 3).
    """
    w = np.timedelta64(pd.Timedelta(window))
    t = df["ts"].to_numpy()
    out = np.empty(len(df), dtype="float32")
    for pos in df.groupby("cc_num", sort=False, observed=True).indices.values():
        tt = t[pos]
        first_in_window = np.searchsorted(tt, tt - w, side="right")
        out[pos] = np.arange(len(tt)) - first_in_window
    return pd.Series(out, index=df.index)


def build_features(df: pd.DataFrame, train_mask: pd.Series | None = None) -> pd.DataFrame:
    """Bangun fitur dari gabungan train+test (supaya riwayat kartu di test lengkap).

    train_mask dipakai untuk frekuensi kategori, agar tidak memakai statistik dari periode test.
    """
    df = df.sort_values(["cc_num", "ts"]).copy()
    g = df.groupby("cc_num", sort=False)

    df["log_amt"] = np.log1p(df["amt"])
    df["hour"] = df["ts"].dt.hour
    df["is_weekend"] = (df["ts"].dt.dayofweek >= 5).astype("int8")
    df["age_years"] = (df["ts"] - df["dob"]).dt.days / 365.25
    df["dist_km"] = haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])
    df["log_city_pop"] = np.log1p(df["city_pop"])

    secs = g["ts"].diff().dt.total_seconds()
    df["log_secs_since_prev"] = np.log1p(secs.fillna(30 * 24 * 3600))

    df["n_txn_1h"] = _rolling_count(df, "1h")
    df["n_txn_24h"] = _rolling_count(df, "24h")

    # Pembanding kebiasaan kartu baru dihitung setelah kartu punya >= MIN_HISTORY transaksi;
    # sebelum itu rata-rata dan simpangan bakunya belum stabil.
    prior_n = g.cumcount()
    prior_mean = g["amt"].transform(lambda s: s.shift().expanding().mean())
    prior_std = g["amt"].transform(lambda s: s.shift().expanding().std())
    enough = prior_n >= MIN_HISTORY
    ratio = df["amt"] / prior_mean
    z = (df["amt"] - prior_mean) / prior_std.replace(0, np.nan)
    df["amt_vs_card_mean"] = ratio.where(enough).fillna(1.0)
    df["amt_z_card"] = z.where(enough).fillna(0.0).clip(-Z_CLIP, Z_CLIP)

    df["is_new_merchant"] = (df.groupby(["cc_num", "merchant"], observed=True).cumcount() == 0).astype("int8")
    df["is_new_category"] = (df.groupby(["cc_num", "category"], observed=True).cumcount() == 0).astype("int8")

    ref = df if train_mask is None else df[train_mask.reindex(df.index)]
    freq = ref["category"].value_counts(normalize=True)
    df["category_freq"] = df["category"].map(freq).astype(float).fillna(0.0)

    return df.sort_index()