"""
Customer Churn Prediction Platform — Level 2 (Intermediate)
app.py : serves the trained churn model behind a FastAPI REST API, with
         request logging (a minimal stand-in for LLMOps-style "monitoring").

Setup   : python train.py   (creates model/churn_pipeline.joblib first)
Run     : uvicorn app:app --reload --port 8000
Docs    : http://localhost:8000/docs  (interactive Swagger UI)
"""
import datetime
import json
import os
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "churn_pipeline.joblib")
LOG_PATH = os.path.join(MODEL_DIR, "prediction_log.jsonl")

app = FastAPI(title="Customer Churn Prediction Platform", version="1.0")
_pipeline = None


class Customer(BaseModel):
    gender: str = Field(examples=["Female"])
    SeniorCitizen: int = Field(examples=[0], ge=0, le=1)
    Partner: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["No"])
    tenure: int = Field(examples=[12], ge=0)
    PhoneService: str = Field(examples=["Yes"])
    MultipleLines: str = Field(examples=["No"])
    InternetService: str = Field(examples=["Fiber optic"])
    OnlineSecurity: str = Field(examples=["No"])
    OnlineBackup: str = Field(examples=["Yes"])
    DeviceProtection: str = Field(examples=["No"])
    TechSupport: str = Field(examples=["No"])
    StreamingTV: str = Field(examples=["Yes"])
    StreamingMovies: str = Field(examples=["Yes"])
    Contract: str = Field(examples=["Month-to-month"])
    PaperlessBilling: str = Field(examples=["Yes"])
    PaymentMethod: str = Field(examples=["Electronic check"])
    MonthlyCharges: float = Field(examples=[85.4])
    TotalCharges: float = Field(examples=[1024.8])


class PredictionResponse(BaseModel):
    churn_probability: float
    will_churn: bool
    model_version: str


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet. Run `python train.py` first.",
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def log_prediction(payload: dict, probability: float):
    os.makedirs(MODEL_DIR, exist_ok=True)
    record = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "input": payload,
        "churn_probability": probability,
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: Customer):
    pipeline = get_pipeline()
    df = pd.DataFrame([customer.model_dump()])
    proba = float(pipeline.predict_proba(df)[0, 1])
    log_prediction(customer.model_dump(), proba)
    return PredictionResponse(
        churn_probability=round(proba, 4),
        will_churn=proba >= 0.5,
        model_version="xgboost-v1",
    )


@app.get("/metrics")
def metrics():
    """Very lightweight monitoring: count + average predicted churn rate so far."""
    if not os.path.exists(LOG_PATH):
        return {"total_predictions": 0}
    with open(LOG_PATH) as f:
        records = [json.loads(line) for line in f]
    if not records:
        return {"total_predictions": 0}
    avg_prob = sum(r["churn_probability"] for r in records) / len(records)
    return {"total_predictions": len(records), "avg_predicted_churn_probability": round(avg_prob, 4)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
