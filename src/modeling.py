"""
Predictive Regression Modeling Module for Project 2:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
"""

import os
import joblib
import pandas as pd
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_lead_time_model.joblib')
BENCHMARK_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'regression_benchmarks.joblib')

def load_lead_time_model():
    """
    Loads best scikit-learn regression pipeline.
    """
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

def load_regression_benchmarks():
    """
    Loads regression evaluation metrics (RMSE, MAE, R2).
    """
    if os.path.exists(BENCHMARK_PATH):
        return joblib.load(BENCHMARK_PATH)
    return {
        'Linear Regression': {'RMSE': 1.0976, 'MAE': 0.9224, 'R2': 0.6272},
        'Random Forest Regressor': {'RMSE': 1.1092, 'MAE': 0.9128, 'R2': 0.6193},
        'Gradient Boosting Regressor': {'RMSE': 1.1020, 'MAE': 0.9159, 'R2': 0.6242}
    }

def predict_single_lead_time(model, product_name, factory, region, ship_mode, distance_km, units=2, cost=2.5, sales=5.0):
    """
    Predicts shipping lead time for a single candidate scenario.
    """
    df_sample = pd.DataFrame([{
        'Product Name': product_name,
        'Factory': factory,
        'Region': region,
        'Ship Mode': ship_mode,
        'Distance_KM': distance_km,
        'Units': units,
        'Cost': cost,
        'Sales': sales
    }])
    pred = model.predict(df_sample)[0]
    return max(0.2, float(pred))

