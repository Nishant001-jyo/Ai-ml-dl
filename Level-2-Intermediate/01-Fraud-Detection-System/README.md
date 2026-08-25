# 💳 Fraud Detection System

**Level:** 🟡 Intermediate | **Topic:** XGBoost on imbalanced data | **Roadmap section:** 2. Classification → XGBoost/LightGBM

## What it does
Trains an XGBoost classifier to catch fraudulent transactions in a realistic
~2%-fraud-rate dataset, using `scale_pos_weight` for class imbalance and
**PR-AUC** (not plain accuracy/ROC-AUC) as the primary metric, then picks an
operating threshold by maximizing F1.

Data is synthetic (`make_classification`, 50k rows) — the real Kaggle
"Credit Card Fraud" CSV is 150MB+ and not fetchable in this sandbox; swap it
in via `load_data()` if you have it locally.

## Concepts practiced
- Handling severe class imbalance (`scale_pos_weight`, PR curves)
- Why accuracy is misleading on imbalanced data
- Threshold tuning instead of the default 0.5 cutoff
- XGBoost feature importances

## How to run
```bash
pip install -r requirements.txt
python main.py
```

## Sample output
```
PR-AUC   : 0.8122
Best F1 threshold: 0.771 (F1=0.769)
```

## Next steps to extend it
- Try `imbalanced-learn`'s SMOTE and compare against class weighting
- Add SHAP explanations for individual flagged transactions
- Wrap the saved model behind a FastAPI `/score` endpoint (see `Level-3-Hard/04-LLM-Gateway` for API-serving patterns)
