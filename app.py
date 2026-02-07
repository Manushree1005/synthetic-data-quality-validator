import streamlit as st
import pandas as pd

from src.statistical_similarity import statistical_similarity
from src.ml_utility import ml_utility
from src.privacy_risk import privacy_risk
from src.score import final_score

st.set_page_config(page_title="Synthetic Data Quality Validator")

st.title("🧪 Synthetic Data Quality Validator")

real_file = st.file_uploader("Upload REAL dataset (CSV)", type="csv")
synth_file = st.file_uploader("Upload SYNTHETIC dataset (CSV)", type="csv")

if real_file and synth_file:
    real_df = pd.read_csv(real_file)
    synth_df = pd.read_csv(synth_file)

    target = st.selectbox("Select Target Column", real_df.columns)

    stat = statistical_similarity(real_df, synth_df)
    ml = ml_utility(real_df, synth_df, target)
    privacy = privacy_risk(
        real_df.select_dtypes("number"),
        synth_df.select_dtypes("number")
    )

    score = final_score(stat, ml, privacy)

    st.subheader("📊 Results")
    st.metric("Statistical Similarity", stat)
    st.metric("ML Utility", ml)
    st.metric("Privacy Risk", privacy)

    st.success(f"✅ Overall Quality Score: {score} / 100")
