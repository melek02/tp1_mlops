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
    model_version = _state["meta"].get("registry_version")
    row = pd.DataFrame(
        [[getattr(patient, feature.replace(" ", "_")) for feature in FEATURES]],
        columns=FEATURES,
    )

    prediction = int(model.predict(row)[0])
    proba_malignant = float(model.predict_proba(row)[0, 1])

    _state["n"] += 1
    _state["n_malignant"] += prediction

    record = {
        "timestamp": datetime.now().isoformat(),
        **{feature: float(row.iloc[0][feature]) for feature in FEATURES},
        "prediction": prediction,
        "proba_malignant": proba_malignant,
    }
    with open(PRED_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return {
        "malignant": prediction,
        "proba_malignant": proba_malignant,
        "model_version": model_version,
    }


@app.get("/stats")
def stats():
    return {"n_predictions": _state["n"], "n_malignant": _state["n_malignant"]}
