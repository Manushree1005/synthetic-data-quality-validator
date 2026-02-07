from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

def ml_utility(real_df, synth_df, target):
    X_syn = synth_df.drop(columns=[target]).copy()
    y_syn = synth_df[target].copy()

    X_real = real_df.drop(columns=[target]).copy()
    y_real = real_df[target].copy()

    # Encode categorical features
    for col in X_syn.columns:
        if X_syn[col].dtype == "object":
            encoder = LabelEncoder()
            combined = list(X_syn[col].astype(str)) + list(X_real[col].astype(str))
            encoder.fit(combined)

            X_syn[col] = encoder.transform(X_syn[col].astype(str))
            X_real[col] = encoder.transform(X_real[col].astype(str))

    # Encode target if categorical
    if y_syn.dtype == "object":
        enc_y = LabelEncoder()
        enc_y.fit(list(y_syn.astype(str)) + list(y_real.astype(str)))
        y_syn = enc_y.transform(y_syn.astype(str))
        y_real = enc_y.transform(y_real.astype(str))

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_syn, y_syn)

    preds = model.predict(X_real)
    return round(accuracy_score(y_real, preds), 3)
