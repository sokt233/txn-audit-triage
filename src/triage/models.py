"""Detektor anomali (tanpa label) dan model pembanding (dengan label)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def fit_iforest(X: pd.DataFrame, cfg: dict) -> IsolationForest:
    p = cfg["models"]["iforest"]
    model = IsolationForest(
        n_estimators=p["n_estimators"],
        max_samples=p["max_samples"],
        contamination="auto",
        random_state=cfg["seed"],
        n_jobs=-1,
    )
    return model.fit(X)


def score_iforest(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """Makin besar = makin aneh (score_samples dibalik tandanya)."""
    return -model.score_samples(X)


class SecondDetector:
    """Detektor kedua: ECOD dari pyod kalau ada, kalau tidak LOF (novelty) pada sampel."""

    def __init__(self, seed: int = 42, lof_sample: int = 50_000):
        self.seed, self.lof_sample = seed, lof_sample
        self.name, self.model, self.scaler = None, None, None

    def fit(self, X: pd.DataFrame):
        try:
            from pyod.models.ecod import ECOD

            self.model, self.name = ECOD(n_jobs=-1).fit(X.to_numpy()), "ecod"
        except ImportError:
            sample = X.sample(min(self.lof_sample, len(X)), random_state=self.seed)
            self.scaler = StandardScaler().fit(sample)
            self.model = LocalOutlierFactor(n_neighbors=35, novelty=True).fit(self.scaler.transform(sample))
            self.name = "lof"
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.name == "ecod":
            return self.model.decision_function(X.to_numpy())
        return -self.model.score_samples(self.scaler.transform(X))


def fit_xgb_baseline(X: pd.DataFrame, y: pd.Series, seed: int = 42):
    """Batas atas: model berlabel. Hanya untuk pembanding, bukan sistem utama."""
    from xgboost import XGBClassifier

    pos = float(y.sum())
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(len(y) - pos) / max(pos, 1),
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=-1,
    )
    return model.fit(X, y)
