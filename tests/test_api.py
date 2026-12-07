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
    assert r.json()["malignant"] in (0, 1)
    assert 0 <= r.json()["proba_malignant"] <= 1


def test_predict_invalid(payload):
    invalid_payload = payload.copy()
    invalid_payload.pop(next(iter(invalid_payload)))  # champ manquant
    r = client.post("/predict", json=invalid_payload)
    assert r.status_code == 422
