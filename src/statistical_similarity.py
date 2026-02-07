import numpy as np
from scipy.stats import ks_2samp

def statistical_similarity(real_df, synth_df):
    scores = []
    numeric_cols = real_df.select_dtypes(include=np.number).columns

    for col in numeric_cols:
        stat, _ = ks_2samp(real_df[col], synth_df[col])
        scores.append(1 - stat)

    return round(float(np.mean(scores)), 3)
