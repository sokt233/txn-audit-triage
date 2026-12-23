"""Dashboard auditor: daftar top-k beserta kartu alasan.

Jalankan dari root repo:  streamlit run app/streamlit_app.py
Butuh reports/topk_reasons.csv dan reports/topk_results.csv (dibuat notebook 05 dan 06).
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REASONS = ROOT / "reports" / "topk_reasons.csv"
RESULTS = ROOT / "reports" / "topk_results.csv"

st.set_page_config(page_title="Txn Audit Triage", layout="wide")
st.title("Txn Audit Triage")
st.caption("Daftar transaksi yang disarankan untuk diperiksa, diurutkan dari skor risiko gabungan.")

if not REASONS.exists():
    st.warning("Jalankan notebook 05 dan 06 dulu untuk membuat file di folder reports/.")
    st.stop()

df = pd.read_csv(REASONS)

with st.sidebar:
    k = st.slider("Kapasitas review (k)", 50, len(df), min(500, len(df)), step=50)
    cats = st.multiselect("Kategori merchant", sorted(df["category"].unique()))

view = df.head(k)
if cats:
    view = view[view["category"].isin(cats)]

c1, c2, c3 = st.columns(3)
c1.metric("Transaksi ditampilkan", f"{len(view):,}")
c2.metric("Total nominal", f"${view['amt'].sum():,.0f}")
c3.metric("Rata-rata skor risiko", f"{view['risk_score'].mean():.3f}")

show = ["rank", "trans_num", "ts", "category", "amt", "risk_score", "reason_1", "reason_2", "reason_3"]
st.dataframe(view[[c for c in show if c in view.columns]], use_container_width=True, hide_index=True)

if RESULTS.exists():
    st.subheader("Hasil evaluasi top-k")
    st.dataframe(pd.read_csv(RESULTS), use_container_width=True, hide_index=True)
