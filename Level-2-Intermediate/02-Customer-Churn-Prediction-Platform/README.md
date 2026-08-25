# 📉 Customer Churn Prediction Platform

**Level:** 🟡 Intermediate | **Topic:** Classification, served as an API | **Roadmap section:** 2. Classification + 16. LLMOps (monitoring pattern)

## What it does
The "platform" version of Level 1's churn project: trains Logistic Regression
vs XGBoost, picks the best by F1, then **serves it behind a FastAPI REST API**
with request logging as a lightweight stand-in for production monitoring.

## Project structure
```
02-Customer-Churn-Prediction-Platform/
├── data/telco_churn.csv
├── train.py     # trains + saves model/churn_pipeline.joblib + schema.json
├── app.py        # FastAPI serving app (/predict, /health, /metrics)
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
python train.py                          # 1) train and save the model
uvicorn app:app --reload --port 8000      # 2) serve it
```
Then open **http://localhost:8000/docs** for interactive Swagger docs, or:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":2,
  "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
  "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
  "PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":95.5,"TotalCharges":190.0
}'
```

## Concepts practiced
- Separating **training** from **serving**
- `pydantic` request validation
- A `/metrics` endpoint — the seed of real observability (see `Level-3-Hard/04-LLM-Gateway`)
- Logging every prediction for later monitoring/drift analysis

## Next steps to extend it
- Add authentication (API key header) and rate limiting
- Persist logs to a real DB and build a small dashboard over them
- Add a `/predict/batch` endpoint for scoring a CSV of customers
