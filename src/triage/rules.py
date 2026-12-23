"""Aturan audit sederhana: tiap aturan memberi bendera 0/1 yang mudah dijelaskan."""
from __future__ import annotations

import numpy as np
import pandas as pd

RULE_COLS = ["r_round_amount", "r_night", "r_below_threshold", "r_burst_1h", "r_far_from_home"]


def rule_flags(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Butuh kolom amt, hour, n_txn_1h, dist_km (jalankan build_features dulu)."""
    rc = cfg["rules"]
    out = pd.DataFrame(index=df.index)
    amt = df["amt"]
    out["r_round_amount"] = ((amt >= 10) & (np.isclose(amt % 10, 0))).astype("int8")
    out["r_night"] = df["hour"].isin(rc["night_hours"]).astype("int8")
    below = np.zeros(len(df), dtype=bool)
    for t in rc["thresholds"]:
        below |= ((amt >= t * (1 - rc["below_margin"])) & (amt < t)).to_numpy()
    out["r_below_threshold"] = below.astype("int8")
    out["r_burst_1h"] = (df["n_txn_1h"] >= rc["burst_1h"]).astype("int8")
    out["r_far_from_home"] = (df["dist_km"] >= rc["far_km"]).astype("int8")
    out["rule_score"] = out[RULE_COLS].sum(axis=1)
    return out
