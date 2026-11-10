"""
Route & Product Clustering Module for Project 2:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
"""

import os
import joblib
import pandas as pd
import numpy as np

KMEANS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'route_clustering_kmeans.joblib')
SCALER_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'clustering_scaler.joblib')

CLUSTER_DESCRIPTIONS = {
    0: {
        'name': 'Standard Regional Flow',
        'desc': 'Balanced distances (~1,200 km) and typical 4.2-day lead times. Low operational friction.',
        'color': '#3B82F6'
    },
    1: {
        'name': 'Long-Haul High Latency',
        'desc': 'Trans-continental routes (>2,800 km) with extended 5.5-day transit times. Prime reallocation candidates.',
        'color': '#EF4444'
    },
    2: {
        'name': 'High-Volume Bulk Freight',
        'desc': 'High unit count orders generating major logistics weight. Substantial fuel cost sensitivity.',
        'color': '#F59E0B'
    },
    3: {
        'name': 'High-Margin Express Corridor',
        'desc': 'High-profit premium orders utilizing expedited shipping. Critical SLA protection required.',
        'color': '#10B981'
    }
}

def analyze_route_clusters(df):
    """
    Groups routes by cluster and computes characteristic statistics.
    """
    if 'Route_Cluster' not in df.columns:
        if os.path.exists(KMEANS_PATH) and os.path.exists(SCALER_PATH):
            kmeans = joblib.load(KMEANS_PATH)
            scaler = joblib.load(SCALER_PATH)
            feat = df[['Distance_KM', 'Lead_Time_Days', 'Units', 'Gross Profit']].fillna(0)
            X = scaler.transform(feat)
            df['Route_Cluster'] = kmeans.predict(X)
        else:
            # Fallback quantile clustering
            df['Route_Cluster'] = pd.qcut(df['Distance_KM'], q=4, labels=[0, 1, 2, 3]).astype(int)

    summary = df.groupby('Route_Cluster').agg(
        order_count=('Row ID', 'count'),
        avg_distance_km=('Distance_KM', 'mean'),
        avg_lead_time=('Lead_Time_Days', 'mean'),
        avg_units=('Units', 'mean'),
        total_profit=('Gross Profit', 'sum')
    ).reset_index()

    summary['cluster_name'] = summary['Route_Cluster'].apply(lambda x: CLUSTER_DESCRIPTIONS.get(x, {}).get('name', f'Cluster {x}'))
    summary['description'] = summary['Route_Cluster'].apply(lambda x: CLUSTER_DESCRIPTIONS.get(x, {}).get('desc', ''))

    return summary

