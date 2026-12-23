"""Kartu alasan per transaksi (SHAP) dan cek apakah alasannya masuk akal (RQ5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def shap_values_iforest(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP untuk IsolationForest menjelaskan panjang jalur rata-rata.

    Jalur pendek = aneh, jadi kontribusi NEGATIF = mendorong ke arah anomali.
    Notebook 06 mengecek tanda ini: total SHAP harus berkorelasi negatif dengan skor anomali.
    """
    import shap

    return shap.TreeExplainer(model).shap_values(X)


def reason_cards(shap_vals: np.ndarray, X: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Untuk tiap transaksi: fitur yang paling mendorong ke arah anomali, beserta nilai mentahnya."""
    cols = np.array(X.columns)
    order = np.argsort(shap_vals, axis=1)[:, :top_n]  # paling negatif dulu
    rows = []
    for i, idx in enumerate(order):
        row = {}
        for j, c in enumerate(idx, start=1):
            row[f"reason_{j}"] = f"{cols[c]} = {X.iat[i, c]:.3g}"
            row[f"reason_{j}_shap"] = float(shap_vals[i, c])
        rows.append(row)
    return pd.DataFrame(rows, index=X.index)


def rq5_alignment(shap_vals: np.ndarray, X: pd.DataFrame, y: pd.Series) -> dict:
    """Bandingkan peringkat fitur menurut SHAP dengan selisih nyata fraud vs normal.

    Selisih nyata = |beda rata-rata| / simpangan baku (standardized mean difference).
    Label hanya dipakai di sini, untuk menguji penjelasan, bukan untuk melatih.
    """
    shap_imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=X.columns)
    y = np.asarray(y)
    std = X.std(ddof=0).replace(0, np.nan)
    smd = ((X[y == 1].mean() - X[y == 0].mean()).abs() / std).fillna(0)
    rho, p = spearmanr(shap_imp, smd)
    table = pd.DataFrame({"shap_importance": shap_imp, "std_mean_diff": smd})
    table = table.sort_values("shap_importance", ascending=False)
    return {"spearman_rho": float(rho), "p_value": float(p), "table": table}
