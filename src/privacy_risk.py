from sklearn.neighbors import NearestNeighbors
import numpy as np

def privacy_risk(real_df, synth_df):
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(real_df)

    distances, _ = nn.kneighbors(synth_df)
    risk = np.mean(distances < 0.01)

    return round(float(risk), 3)
