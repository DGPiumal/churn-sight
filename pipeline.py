"""The reusable training/inference boundary. All models share a fitted encoder."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
NUM = ['tenure', 'MonthlyCharges', 'TotalCharges']
CAT = ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService',
       'OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
       'StreamingMovies','Contract','PaperlessBilling','PaymentMethod']
FEATURES = ['SeniorCitizen'] + NUM + CAT
REDUNDANT = {'No internet service','No phone service'}
def clean_data(path):
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    return df.dropna(subset=['TotalCharges']).loc[:, FEATURES + ['Churn']].copy()
def encode(df, encoder, kept):
    return encoder.transform(df[FEATURES])[:, kept].astype(np.float32)
def mlp_scores(matrix, weights):
    hidden = np.maximum(matrix @ weights['w1'] + weights['b1'], 0)
    logits = hidden @ weights['w2'] + weights['b2']
    return (1 / (1 + np.exp(-np.clip(logits, -60, 60)))).reshape(-1)
def load_bundle():
    from xgboost import XGBClassifier
    enc = joblib.load(ART/'encoder.joblib')
    config = json.loads((ART/'evaluation.json').read_text())
    xgb = XGBClassifier()
    xgb.load_model(ART/'xgboost.json')
    with np.load(ART/'mlp_weights.npz') as weights:
        w = dict(weights)
    return enc, config, xgb, w
def predict(df, bundle, model):
    enc, cfg, xgb, w = bundle
    matrix = encode(df, enc, cfg['kept'])
    return xgb.predict_proba(matrix)[:,1] if model == 'XGBoost' else mlp_scores(matrix,w)
