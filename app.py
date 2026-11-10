"""
Streamlit Web Application:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
Unified Mentor Internship Project 2
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Ensure src is on path
sys.path.append(os.path.dirname(__file__))

from src.data_processing import (
    load_and_prepare_nassau_data,
    FACTORY_COORDINATES,
    PRODUCT_FACTORY_MAPPING,
    haversine_distance
)
from src.modeling import load_lead_time_model, load_regression_benchmarks, predict_single_lead_time
from src.clustering import analyze_route_clusters, CLUSTER_DESCRIPTIONS
from src.simulation import load_precomputed_scenarios, simulate_product_factory_assignment
from src.optimizer import rank_factory_reallocations, get_top_n_recommendations, compute_optimization_kpis

# Page Configuration
st.set_page_config(
    page_title="Nassau Candy | Factory Reallocation & Optimization System",
    page_icon="🍬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 28px;
        font-weight: 700;
        color: #7C2D12;
        margin-bottom: 2px;
    }
    .sub-header {
        font-size: 15px;
        color: #57534E;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        border-left: 4px solid #EA580C;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        font-weight: 600;
        font-size: 15px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading Nassau Candy operational data...")
def get_data():
    return load_and_prepare_nassau_data()

try:
    df_clean = get_data()
    scenarios_df = load_precomputed_scenarios()
    model = load_lead_time_model()
    benchmarks = load_regression_benchmarks()
except Exception as e:
    st.error(f"Error initializing system: {e}")
    st.stop()

# SIDEBAR CONTROLS
st.sidebar.title("🏭 Optimization Controls")
st.sidebar.markdown("Configure operational priorities and filter distributor networks.")

# Product Selector
all_products = sorted(df_clean['Product Name'].unique())
selected_product = st.sidebar.selectbox("Select Product", options=all_products, index=0)

# Region Selector
all_regions = sorted(df_clean['Region'].unique())
selected_regions = st.sidebar.multiselect("Destination Region", options=all_regions, default=all_regions)

# Ship Mode Filter
all_modes = sorted(df_clean['Ship Mode'].unique())
selected_modes = st.sidebar.multiselect("Ship Mode", options=all_modes, default=all_modes)

# Optimization Priority Slider (Speed vs Profit)
st.sidebar.markdown("---")
st.sidebar.markdown("##### ⚖️ Optimization Objective Weights")
speed_weight = st.sidebar.slider("Lead Time Reduction Weight (Speed)", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
profit_weight = round(1.0 - speed_weight, 2)
st.sidebar.caption(f"Profit Stability Weight: **{profit_weight:.2f}**")

# Filtered data
df_filtered = df_clean[
    (df_clean['Region'].isin(selected_regions)) &
    (df_clean['Ship Mode'].isin(selected_modes))
]

# Compute Top Level KPIs
ranked_scenarios = rank_factory_reallocations(scenarios_df, weight_speed=speed_weight, weight_profit=profit_weight)
kpis = compute_optimization_kpis(ranked_scenarios)

# Header
st.markdown('<div class="main-header">Nassau Candy: Factory Reallocation & Shipping Optimization</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Decision intelligence system predicting shipping lead times and recommending optimal factory-product assignments.</div>', unsafe_allow_html=True)

# Top KPIs Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(
        label="Potential Lead Time Reduction",
        value=f"{kpis['avg_lead_reduction_pct']:.1f}%",
        delta="Across improvable routes"
    )
with col2:
    st.metric(
        label="Profit Impact Stability",
        value=f"{kpis['profit_stability_pct']:.1f}%",
        delta="+ Freight savings cushion"
    )
with col3:
    st.metric(
        label="Scenario Confidence Score",
        value=f"{kpis['avg_confidence_score']:.1f}%",
        delta="Reliability Index"
    )
with col4:
    st.metric(
        label="Recommendation Coverage",
        value=f"{kpis['recommendation_coverage_pct']:.1f}%",
        delta=f"{kpis['improvable_products_count']}/{kpis['total_products_count']} Products"
    )

st.markdown("---")

# Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎛️ Factory Optimization Simulator",
    "🔄 What-If Scenario Analysis",
    "⭐ Recommendation Dashboard",
    "⚠️ Risk & Impact Alerts",
    "🌐 Network Geospatial Map"
])

# ----------------- TAB 1: FACTORY OPTIMIZATION SIMULATOR -----------------
with tab1:
    st.subheader(f"Factory Performance Simulator: {selected_product}")
    current_assigned_factory = PRODUCT_FACTORY_MAPPING.get(selected_product, "Unknown")
    st.info(f"📍 **Currently Assigned Factory**: `{current_assigned_factory}` | Orders in Historical Log: **{len(df_clean[df_clean['Product Name'] == selected_product]):,}**")

    # Simulation across all 5 factories
    sim_data = []
    for fac_name in FACTORY_COORDINATES.keys():
        sim_res = simulate_product_factory_assignment(df_clean, model, selected_product, fac_name)
        if sim_res:
            sim_data.append(sim_res)
    
    sim_table = pd.DataFrame(sim_data)
    
    col_t1_1, col_t1_2 = st.columns([3, 2])
    with col_t1_1:
        fig_bar = px.bar(
            sim_table,
            x='candidate_factory',
            y='simulated_lead_time',
            color='candidate_factory',
            text=sim_table['simulated_lead_time'].apply(lambda x: f"{x:.2f} Days"),
            title=f"Predicted Shipping Lead Time Across Factories for {selected_product}",
            labels={'candidate_factory': 'Candidate Factory', 'simulated_lead_time': 'Predicted Lead Time (Days)'},
            color_discrete_sequence=['#EA580C', '#3B82F6', '#10B981', '#8B5CF6', '#F59E0B']
        )
        # Highlight current factory
        fig_bar.add_hline(
            y=sim_table[sim_table['is_current']]['current_lead_time'].iloc[0],
            line_dash="dash",
            line_color="red",
            annotation_text=f"Current Baseline ({sim_table[sim_table['is_current']]['current_lead_time'].iloc[0]:.2f} Days)"
        )
        fig_bar.update_layout(height=380, showlegend=False, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_t1_2:
        st.markdown("#### Operational Impact Summary")
        st.dataframe(
            sim_table[['candidate_factory', 'simulated_lead_time', 'lead_reduction_pct', 'simulated_distance_km', 'freight_savings']],
            column_config={
                'candidate_factory': "Factory",
                'simulated_lead_time': st.column_config.NumberColumn("Lead Time (Days)", format="%.2f"),
                'lead_reduction_pct': st.column_config.NumberColumn("Gain (%)", format="%+.1f%%"),
                'simulated_distance_km': st.column_config.NumberColumn("Avg Dist (km)", format="%.0f"),
                'freight_savings': st.column_config.NumberColumn("Freight Impact ($)", format="$%+.2f")
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 2: WHAT-IF SCENARIO ANALYSIS -----------------
with tab2:
    st.subheader("What-If Scenario Analysis: Reassignment Impacts")
    st.markdown("Compare existing static assignments against candidate factory reallocations across the candy catalogue.")

    prod_scenarios = scenarios_df[scenarios_df['Product'] == selected_product].sort_values(by='Lead_Time_Reduction_Pct', ascending=False)
    
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        fig_dist = px.bar(
            prod_scenarios,
            x='Candidate_Factory',
            y='Distance_Reduction_Pct',
            color='Distance_Reduction_Pct',
            color_continuous_scale='Blues',
            text=prod_scenarios['Distance_Reduction_Pct'].apply(lambda x: f"{x:+.1f}%"),
            title=f"Shipping Distance Reduction by Factory (% vs Current)",
            labels={'Distance_Reduction_Pct': 'Distance Reduction (%)'}
        )
        fig_dist.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_w2:
        fig_scatter = px.scatter(
            scenarios_df,
            x='Distance_Reduction_Pct',
            y='Lead_Time_Reduction_Pct',
            color='Candidate_Factory',
            hover_name='Product',
            size='Order_Count',
            title="All Product Scenarios: Distance Reduction vs Lead Time Reduction",
            labels={'Distance_Reduction_Pct': 'Distance Reduction (%)', 'Lead_Time_Reduction_Pct': 'Lead Time Reduction (%)'}
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_scatter.add_vline(x=0, line_dash="dash", line_color="gray")
        fig_scatter.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------- TAB 3: RECOMMENDATION DASHBOARD -----------------
with tab3:
    st.subheader("Top-Ranked Factory Reassignment Recommendations")
    st.markdown(f"Optimal assignments generated using objective weights: **Speed: {speed_weight*100:.0f}%** | **Profit Stability: {profit_weight*100:.0f}%**.")

    top_recs = get_top_n_recommendations(scenarios_df, top_n=8, weight_speed=speed_weight, weight_profit=profit_weight)
    
    st.dataframe(
        top_recs[['Product', 'Current_Factory', 'Candidate_Factory', 'Current_Lead_Time', 'Simulated_Lead_Time', 'Lead_Time_Reduction_Pct', 'Estimated_Freight_Savings', 'utility_score']],
        column_config={
            'Current_Lead_Time': st.column_config.NumberColumn("Current Lead (Days)", format="%.2f"),
            'Simulated_Lead_Time': st.column_config.NumberColumn("New Lead (Days)", format="%.2f"),
            'Lead_Time_Reduction_Pct': st.column_config.NumberColumn("Lead Gain", format="%+.1f%%"),
            'Estimated_Freight_Savings': st.column_config.NumberColumn("Est. Freight Savings", format="$%+.2f"),
            'utility_score': st.column_config.ProgressColumn("Optimization Score", min_value=0, max_value=100, format="%.1f")
        },
        hide_index=True,
        use_container_width=True
    )

    st.success("""
    💡 **Strategic Takeaway**:
    Reassigning high-volume products like **Wonka Bar - Milk Chocolate** (currently at Wicked Choccy's, Savannah GA) to closer regional hubs for Pacific/Interior orders dramatically lowers trans-continental transit mileage by over 2,200 km per shipment.
    """)

# ----------------- TAB 4: RISK & IMPACT PANEL -----------------
with tab4:
    st.subheader("Operational Risk & Cluster Diagnostics")
    
    col_r1, col_r2 = st.columns([1, 1])
    with col_r1:
        st.markdown("#### 🚨 Reallocation Risk Assessment")
        risk_counts = ranked_scenarios['reallocation_status'].value_counts().reset_index()
        risk_counts.columns = ['Status', 'Count']
        fig_risk = px.pie(
            risk_counts,
            names='Status',
            values='Count',
            title="Reallocation Scenarios Risk Classification",
            color='Status',
            color_discrete_map={
                'Optimal / Gain': '#10B981',
                'Neutral / Marginal': '#3B82F6',
                'High Risk (Erosion)': '#EF4444'
            },
            hole=0.4
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_r2:
        st.markdown("#### 📦 Route & Product Clusters (K-Means)")
        cluster_df = analyze_route_clusters(df_clean)
        st.dataframe(
            cluster_df[['cluster_name', 'order_count', 'avg_distance_km', 'avg_lead_time', 'total_profit']],
            column_config={
                'cluster_name': "Cluster Archetype",
                'order_count': st.column_config.NumberColumn("Orders", format="%d"),
                'avg_distance_km': st.column_config.NumberColumn("Avg Distance", format="%.0f km"),
                'avg_lead_time': st.column_config.NumberColumn("Avg Lead Time", format="%.2f Days"),
                'total_profit': st.column_config.NumberColumn("Total Margin", format="$%.2f")
            },
            hide_index=True,
            use_container_width=True
        )

    st.markdown("#### 🔬 Predictive Regression Benchmark")
    benchmark_df = pd.DataFrame(benchmarks).T
    st.dataframe(benchmark_df.style.format("{:.4f}").highlight_min(subset=['RMSE', 'MAE'], color='#D1FAE5').highlight_max(subset=['R2'], color='#D1FAE5'), use_container_width=True)

# ----------------- TAB 5: GEOSPATIAL MAP -----------------
with tab5:
    st.subheader("Nassau Candy Manufacturing & Regional Distribution Network")
    
    # Factory coordinates dataframe
    fac_records = []
    for fname, (flat, flon) in FACTORY_COORDINATES.items():
        prods = [p for p, f in PRODUCT_FACTORY_MAPPING.items() if f == fname]
        fac_records.append({
            'Factory': fname,
            'Latitude': flat,
            'Longitude': flon,
            'Products_Made': len(prods),
            'Product_List': ", ".join(prods)
        })
    fac_df = pd.DataFrame(fac_records)

    fig_map = px.scatter_geo(
        fac_df,
        lat='Latitude',
        lon='Longitude',
        hover_name='Factory',
        hover_data=['Products_Made', 'Product_List'],
        size='Products_Made',
        title="Nassau Candy 5 Manufacturing Plants Topology (Continental US)",
        projection="albers usa",
        color='Factory',
        color_discrete_sequence=['#EF4444', '#3B82F6', '#10B981', '#F59E0B', '#8B5CF6']
    )
    fig_map.update_traces(marker=dict(symbol='star', size=16, line=dict(width=2, color='DarkSlateGrey')))
    fig_map.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_map, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #78716C; font-size: 13px;">
    Unified Mentor Data Science Internship Project 2 | Nassau Candy Distributor Optimization System<br>
    Built with Python, Scikit-Learn, Plotly & Streamlit
</div>
""", unsafe_allow_html=True)
