import hashlib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from .config import FEATURES, TARGET, RAW_PATH


def make_raw_dataset(path=RAW_PATH):
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame[FEATURES].copy()
    df[TARGET] = (1 - bunch.target).astype(int)      # sklearn : 0 = malin ; on inverse
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def validate_data(df):
    # Retourne la liste des erreurs détectées ([] si les données sont valides).
    errors = []
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        return [f"colonnes manquantes : {missing}"]
    if df[FEATURES + [TARGET]].isna().any().any():
        errors.append("valeurs manquantes détectées")
    if (df[FEATURES] < 0).any().any():
        errors.append("valeurs négatives dans les caractéristiques")
    if not set(df[TARGET].dropna().unique()) <= {0, 1}:
        errors.append("la cible n'est pas binaire")
    share = df[TARGET].mean()
    if not 0.20 <= share <= 0.80:
        errors.append(f"part de malins hors de [20 %, 80 %] : {share:.2f}")
    return errors


def fingerprint(path=RAW_PATH):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
