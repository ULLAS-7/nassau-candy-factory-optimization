"""
Scenario Simulation Engine Module for Project 2:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
"""

import os
import joblib
import pandas as pd
import numpy as np
from src.data_processing import FACTORY_COORDINATES, haversine_distance

SCENARIOS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'precomputed_scenarios.joblib')

def load_precomputed_scenarios():
    """
    Loads precomputed 75 reallocation scenarios (15 products * 5 factories).
    """
    if os.path.exists(SCENARIOS_PATH):
        return joblib.load(SCENARIOS_PATH)
    return None

def simulate_product_factory_assignment(df_clean, model, product_name, candidate_factory):
    """
    Simulates real-time reallocation of a specific product to a candidate factory.
    """
    prod_df = df_clean[df_clean['Product Name'] == product_name]
    if len(prod_df) == 0:
        return None

    current_factory = prod_df['Factory'].iloc[0]
    curr_dist_mean = prod_df['Distance_KM'].mean()
    curr_profit = prod_df['Gross Profit'].sum()
    order_count = len(prod_df)

    cand_lat, cand_lon = FACTORY_COORDINATES[candidate_factory]
    new_distances = haversine_distance(
        cand_lat, cand_lon,
        prod_df['Dest_Lat'].values, prod_df['Dest_Lon'].values
    )
    new_dist_mean = new_distances.mean()

    # Same orders, new origin plant: only the shipping distance changes
    sim_features = prod_df[['Product Name', 'Region', 'Ship Mode', 'Distance_KM', 'Units', 'Cost', 'Sales']].copy()

    # Compare model against model, so fit error on the baseline is not counted as a gain
    curr_lead_mean = float(model.predict(sim_features).mean())
    sim_features['Distance_KM'] = new_distances
    predicted_lead_mean = max(0.5, float(model.predict(sim_features).mean()))

    lead_reduction_pct = ((curr_lead_mean - predicted_lead_mean) / max(curr_lead_mean, 0.1)) * 100.0
    distance_reduction_pct = ((curr_dist_mean - new_dist_mean) / max(curr_dist_mean, 1.0)) * 100.0

    # Freight sensitivity ($0.04 per km saved per unit batch)
    freight_savings = (curr_dist_mean - new_dist_mean) * 0.04 * (order_count / 100.0)
    simulated_profit = curr_profit + freight_savings
    profit_stability = (simulated_profit / max(curr_profit, 1.0)) * 100.0

    return {
        'product': product_name,
        'current_factory': current_factory,
        'candidate_factory': candidate_factory,
        'order_count': order_count,
        'current_lead_time': curr_lead_mean,
        'simulated_lead_time': predicted_lead_mean,
        'lead_reduction_pct': lead_reduction_pct,
        'current_distance_km': curr_dist_mean,
        'simulated_distance_km': new_dist_mean,
        'distance_reduction_pct': distance_reduction_pct,
        'freight_savings': freight_savings,
        'profit_stability': profit_stability,
        'is_current': (current_factory == candidate_factory)
    }

