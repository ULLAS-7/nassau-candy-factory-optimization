"""
Optimization & Reallocation Recommendation Module for Project 2:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
"""

import pandas as pd
import numpy as np

def rank_factory_reallocations(scenarios_df, weight_speed=0.6, weight_profit=0.4):
    """
    Ranks candidate factory reallocations using a weighted multi-objective utility function:
    Utility Score = (w_speed * Normalized Lead Time Reduction) + 
                    (w_profit * Normalized Freight/Profit Stability)
    """
    df = scenarios_df.copy()

    # Normalization
    min_lead_red = df['Lead_Time_Reduction_Pct'].min()
    max_lead_red = df['Lead_Time_Reduction_Pct'].max()
    denom_lead = max(max_lead_red - min_lead_red, 0.001)
    df['norm_speed'] = (df['Lead_Time_Reduction_Pct'] - min_lead_red) / denom_lead

    min_savings = df['Estimated_Freight_Savings'].min()
    max_savings = df['Estimated_Freight_Savings'].max()
    denom_savings = max(max_savings - min_savings, 0.001)
    df['norm_profit'] = (df['Estimated_Freight_Savings'] - min_savings) / denom_savings

    df['utility_score'] = (weight_speed * df['norm_speed'] + weight_profit * df['norm_profit']) * 100.0

    # Risk level classification. Predicted lead time barely responds to distance in this
    # data, so added distance is what marks a scenario as eroding freight margin.
    conditions = [
        (df['Distance_Reduction_Pct'] < -5.0) | (df['Estimated_Freight_Savings'] < -500.0),
        (df['Lead_Time_Reduction_Pct'] >= 0.0) & (df['Estimated_Freight_Savings'] >= 0.0),
    ]
    choices = ['High Risk (Erosion)', 'Optimal / Gain']
    df['reallocation_status'] = np.select(conditions, choices, default='Neutral / Marginal')

    return df.sort_values(by='utility_score', ascending=False)

def get_top_n_recommendations(scenarios_df, top_n=5, weight_speed=0.6, weight_profit=0.4):
    """
    Extracts top-N distinct product reallocations where the candidate factory improves on current assignment.
    """
    ranked = rank_factory_reallocations(scenarios_df, weight_speed, weight_profit)
    
    # Filter out assignments that are already current factory
    realloc_only = ranked[~ranked['Is_Current']].copy()

    # Get best alternative for each product
    best_per_product = realloc_only.sort_values(by='utility_score', ascending=False).groupby('Product').first().reset_index()

    # Filter to only those with positive lead time reduction or distance reduction
    viable = best_per_product[
        (best_per_product['Lead_Time_Reduction_Pct'] > 0) |
        (best_per_product['Distance_Reduction_Pct'] > 0)
    ]

    return viable.sort_values(by='utility_score', ascending=False).head(top_n)

def compute_optimization_kpis(ranked_df):
    """
    Computes top-level KPIs over the best improving move for each product,
    weighted by order count so that low-volume products don't dominate:
    - Distance Reduction (%)
    - Lead Time Reduction (%)
    - Estimated Freight Savings ($)
    - Recommendation Coverage
    """
    improving = ranked_df[~ranked_df['Is_Current'] & (ranked_df['Distance_Reduction_Pct'] > 0)]
    best = improving.sort_values(by='utility_score', ascending=False).drop_duplicates('Product')
    total_products = ranked_df['Product'].nunique()

    def weighted_reduction(current, simulated):
        before = (best[current] * best['Order_Count']).sum()
        after = (best[simulated] * best['Order_Count']).sum()
        return (before - after) / max(before, 0.001) * 100.0

    return {
        'distance_reduction_pct': weighted_reduction('Current_Distance_KM', 'Simulated_Distance_KM'),
        'lead_reduction_pct': weighted_reduction('Current_Lead_Time', 'Simulated_Lead_Time'),
        'freight_savings': best['Estimated_Freight_Savings'].sum(),
        'recommendation_coverage_pct': len(best) / max(total_products, 1) * 100.0,
        'improvable_products_count': len(best),
        'total_products_count': total_products
    }
