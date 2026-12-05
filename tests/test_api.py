import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.config import FEATURES
from src.data import make_raw_dataset

client = TestClient(app)


@pytest.fixture(scope="module")
def payload():
    df = make_raw_dataset()
    row = df.iloc[0]
    return {f.replace(" ", "_"): float(row[f]) for f in FEATURES}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid(payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["malignant"] in (0, 1)
    assert 0.0 <= body["proba_malignant"] <= 1.0


def test_predict_invalid(payload):
    # valeur négative : refusée par la contrainte ge=0 du schéma
    negatif = {**payload, "mean_radius": -5.0}
    assert client.post("/predict", json=negatif).status_code == 422
    # champ manquant : refusé par le schéma
    incomplet = {k: v for k, v in payload.items() if k != "mean_area"}
    assert client.post("/predict", json=incomplet).status_code == 422
