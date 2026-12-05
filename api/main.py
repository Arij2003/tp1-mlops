import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import Field, create_model

from src.config import FEATURES, MODEL_PATH, META_PATH, PRED_LOG

app = FastAPI(title="API de tri — Breast Cancer (TP MLOps)", version="1.0.0")

# Schéma d'entrée généré à partir de la configuration (noms sans espaces, valeurs >= 0)
Patient = create_model(
    "Patient",
    **{f.replace(" ", "_"): (float, Field(..., ge=0, description=f)) for f in FEATURES},
)

_state = {"model": None, "meta": {}, "n": 0, "n_malignant": 0}


def get_model():
    if _state["model"] is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Modèle indisponible")
        _state["model"] = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            _state["meta"] = json.loads(META_PATH.read_text())
    return _state["model"]


@app.get("/health")
def health():
    get_model()
    return {"status": "ok", "model_version": _state["meta"].get("registry_version")}


@app.post("/predict")
def predict(patient: Patient):
    model = get_model()
    # 1. DataFrame d'une ligne, colonnes dans l'ordre de FEATURES (mean_radius -> "mean radius")
    row = {f: getattr(patient, f.replace(" ", "_")) for f in FEATURES}
    X = pd.DataFrame([row], columns=FEATURES)
    # 2. classe prédite et probabilité de la classe maligne
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    # 3. compteurs
    _state["n"] += 1
    _state["n_malignant"] += pred
    # 4. journalisation : une ligne JSON par requête
    PRED_LOG.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **row,
              "prediction": pred, "proba_malignant": proba}
    with open(PRED_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    # 5. réponse
    return {"malignant": pred, "proba_malignant": proba,
            "model_version": _state["meta"].get("registry_version")}


@app.get("/stats")
def stats():
    return {"n_predictions": _state["n"], "n_malignant": _state["n_malignant"]}
