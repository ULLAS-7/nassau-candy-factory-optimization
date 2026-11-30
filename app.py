"""
Nassau Candy Distributor | Factory Reallocation & Shipping Optimization Platform
Decision Intelligence & Spatial Network Optimization System
Developed for Unified Mentor Data Science Internship
Includes Dynamic Light & Dark Theme Modes and Responsive Collision-Free Layouts.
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

# ----------------- SIDEBAR CONTROLS & THEME TOGGLE -----------------
st.sidebar.markdown("### OPTIMIZATION PARAMETERS")
theme_choice = st.sidebar.radio(
    "Interface Theme",
    ["☀️ Light Mode", "🌙 Dark Mode"],
    index=0,
    horizontal=True,
    help="Toggle between artisanal parchment and dark espresso command mode."
)
is_dark = ("Dark" in theme_choice)

# Dynamic Confectionery Palette
if is_dark:
    bg_color = "#120E0B"
    card_bg = "#1E1712"
    text_primary = "#FAF7F2"
    text_secondary = "#B8A89A"
    border_color = "#382920"
    header_bg = "#0C0907"
    amber_accent = "#E5B066"
    tab_active_bg = "#E5B066"
    tab_active_text = "#120E0B"
    grid_color = "#2E211A"
    map_land = "#1E1712"
    map_ocean = "#0D0907"
    map_coast = "#4A382C"
else:
    bg_color = "#FAF7F2"
    card_bg = "#FFFFFF"
    text_primary = "#1C130E"
    text_secondary = "#786858"
    border_color = "#E8DEC8"
    header_bg = "#1C130E"
    amber_accent = "#C88A35"
    tab_active_bg = "#1C130E"
    tab_active_text = "#FFFFFF"
    grid_color = "#E8DEC8"
    map_land = "#FDFBF7"
    map_ocean = "#E0F2FE"
    map_coast = "#CBD5E1"

FONT_SERIF = "'Fraunces', 'Cinzel', Georgia, serif"
FONT_SANS = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "'JetBrains Mono', 'Space Grotesk', monospace"

# Custom Responsive Anti-Collision CSS
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: {FONT_SANS};
        color: {text_primary} !important;
        background-color: {bg_color} !important;
    }}

    /* Top Executive Command Header */
    .cacao-header {{
        background: {header_bg};
        border-bottom: 3px solid {amber_accent};
        padding: 16px 22px;
        border-radius: 6px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        min-width: 0;
    }}
    .cacao-title {{
        color: #FFFFFF;
        font-family: {FONT_SERIF};
        font-weight: 700;
        font-size: 19px;
        letter-spacing: 0.5px;
    }}
    .cacao-subtitle {{
        color: #C8B9A6;
        font-size: 10.5px;
        letter-spacing: 1px;
        font-family: {FONT_MONO};
        margin-top: 3px;
    }}
    .cacao-chip {{
        background: rgba(200, 138, 53, 0.18);
        border: 1px solid {amber_accent};
        color: #F3E5D8;
        font-size: 10.5px;
        padding: 3px 8px;
        border-radius: 4px;
        font-family: {FONT_MONO};
        white-space: nowrap;
    }}

    /* Metric Tiles */
    .metric-tile {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-radius: 6px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        margin-bottom: 12px;
        min-width: 0;
        overflow: hidden;
    }}
    .metric-tile-label {{
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: {text_secondary};
        font-weight: 600;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    .metric-tile-value {{
        font-size: 26px;
        font-weight: 800;
        color: {text_primary};
        font-family: {FONT_MONO};
        letter-spacing: -0.5px;
        line-height: 1.1;
    }}
    .metric-tile-delta {{
        font-size: 9.5px;
        font-weight: 700;
        padding: 2px 6px;
        border-radius: 3px;
        display: inline-block;
        margin-top: 6px;
        font-family: {FONT_MONO};
        white-space: nowrap;
    }}
    .delta-gain {{
        background: {'#064E3B' if is_dark else '#E8F5E9'};
        color: {'#6EE7B7' if is_dark else '#1B5E20'};
    }}
    .delta-neutral {{
        background: {'#451A03' if is_dark else '#FFF8E1'};
        color: {'#FCD34D' if is_dark else '#E65100'};
    }}

    /* Tab Design */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        border-bottom: 1px solid {border_color};
        padding-bottom: 4px;
        flex-wrap: wrap;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        border-radius: 4px;
        padding: 0 14px;
        color: {text_secondary} !important;
        font-weight: 600;
        font-size: 12.5px;
        letter-spacing: 0.2px;
        background: transparent;
        border: none;
    }}
    .stTabs [aria-selected="true"] {{
        background: {tab_active_bg} !important;
        color: {tab_active_text} !important;
    }}

    /* Editorial Insight Box */
    .insight-card {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-left: 3px solid {amber_accent};
        padding: 16px 20px;
        border-radius: 4px;
        margin: 14px 0;
        min-width: 0;
    }}
    .insight-title {{
        font-family: {FONT_SERIF};
        font-size: 13.5px;
        font-weight: 700;
        color: {text_primary};
        margin-bottom: 4px;
    }}
    .insight-text {{
        font-size: 12.5px;
        color: {text_secondary};
        line-height: 1.55;
    }}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def get_nassau_dataset():
    return load_and_prepare_nassau_data()

try:
    df_clean = get_nassau_dataset()
    scenarios_df = load_precomputed_scenarios()
    model = load_lead_time_model()
    benchmarks = load_regression_benchmarks()
except Exception as err:
    st.error(f"Initialization failure: {err}")
    st.stop()

# ----------------- TOP CONFECTIONERY BRANDING -----------------
st.markdown("""
<div class="cacao-header">
    <div>
        <div class="cacao-title">NASSAU CANDY DISTRIBUTOR</div>
        <div class="cacao-subtitle">FACTORY REALLOCATION &amp; SHIPPING OPTIMIZATION RECOMMENDATION SYSTEM</div>
    </div>
    <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
        <span class="cacao-chip">5 MANUFACTURING PLANTS</span>
        <span class="cacao-chip">15 PRODUCT LINES</span>
        <span class="cacao-chip">10,194 SHIPMENT LOGS</span>
        <span class="cacao-chip">HAVERSINE SPATIAL ENGINE</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("<p style='font-size:11px; color:#786858;'>Configure target confectionery product and spatial priorities.</p>", unsafe_allow_html=True)

all_products = sorted(df_clean['Product Name'].unique())
selected_product = st.sidebar.selectbox("Confectionery Product Line", options=all_products, index=0)

all_regions = sorted(df_clean['Region'].unique())
selected_regions = st.sidebar.multiselect("Destination Territory", options=all_regions, default=all_regions)

all_modes = sorted(df_clean['Ship Mode'].unique())
selected_modes = st.sidebar.multiselect("Carrier Shipping Tier", options=all_modes, default=all_modes)

st.sidebar.markdown("---")
st.sidebar.markdown("##### PARETO OBJECTIVE WEIGHTING")
speed_weight = st.sidebar.slider("Lead Time Reduction (Speed)", min_value=0.0, max_value=1.0, value=0.60, step=0.05)
profit_weight = round(1.0 - speed_weight, 2)
st.sidebar.caption(f"Freight Margin Protection: **{profit_weight*100:.0f}%**")

# Filtered data
df_filtered = df_clean[
    (df_clean['Region'].isin(selected_regions)) &
    (df_clean['Ship Mode'].isin(selected_modes))
]

ranked_scenarios = rank_factory_reallocations(scenarios_df, weight_speed=speed_weight, weight_profit=profit_weight)
kpis = compute_optimization_kpis(ranked_scenarios)

# ----------------- EXECUTIVE KPI STRIP -----------------
col_k1, col_k2, col_k3, col_k4 = st.columns(4)

with col_k1:
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-tile-label">Mean Lead Time Gain</div>
        <div class="metric-tile-value">+{kpis['avg_lead_reduction_pct']:.1f}%</div>
        <span class="metric-tile-delta delta-gain">ACROSS IMPROVABLE ROUTES</span>
    </div>
    """, unsafe_allow_html=True)

with col_k2:
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-tile-label">Freight Margin Stability</div>
        <div class="metric-tile-value">{kpis['profit_stability_pct']:.1f}%</div>
        <span class="metric-tile-delta delta-gain">+ TON-MILE FUEL SAVINGS</span>
    </div>
    """, unsafe_allow_html=True)

with col_k3:
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-tile-label">Scenario Reliability</div>
        <div class="metric-tile-value">{kpis['avg_confidence_score']:.1f}%</div>
        <span class="metric-tile-delta delta-gain">PREDICTION FIDELITY</span>
    </div>
    """, unsafe_allow_html=True)

with col_k4:
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-tile-label">Reallocation Scope</div>
        <div class="metric-tile-value">{kpis['improvable_products_count']}/{kpis['total_products_count']}</div>
        <span class="metric-tile-delta delta-neutral">{kpis['recommendation_coverage_pct']:.0f}% CATALOG COVERAGE</span>
    </div>
    """, unsafe_allow_html=True)

# ----------------- MODULAR TABS -----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "01 // Plant Allocation Simulator",
    "02 // Spatial Reassignment Matrix",
    "03 // Prescriptive Recommendations",
    "04 // Margin Protection & Clusters",
    "05 // Continental Network Topology"
])

# ----------------- TAB 1: PLANT ALLOCATION SIMULATOR -----------------
with tab1:
    current_factory = PRODUCT_FACTORY_MAPPING.get(selected_product, "Unknown")
    prod_orders = len(df_clean[df_clean['Product Name'] == selected_product])
    
    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Active Product Baseline: {selected_product}</div>
        <div class="insight-text">
            Currently manufactured at: <b>{current_factory}</b> | Historical Orders: <b>{prod_orders:,}</b>
        </div>
    </div>
    """, unsafe_allow_html=True)

    sim_data = []
    for fac_name in FACTORY_COORDINATES.keys():
        res = simulate_product_factory_assignment(df_clean, model, selected_product, fac_name)
        if res:
            sim_data.append(res)
    sim_table = pd.DataFrame(sim_data)

    col_t1_left, col_t1_right = st.columns([3, 2])
    with col_t1_left:
        fig_sim = px.bar(
            sim_table,
            x='candidate_factory',
            y='simulated_lead_time',
            color='candidate_factory',
            text=sim_table['simulated_lead_time'].apply(lambda x: f"{x:.2f} Days"),
            title=f"Predicted Shipping Duration Across 5 Plants for {selected_product}",
            color_discrete_sequence=['#C88A35', '#2B1810', '#1E5238', '#A82828', '#64748B'] if not is_dark else ['#E5B066', '#A3773E', '#34D399', '#F87171', '#94A3B8']
        )
        current_baseline = sim_table[sim_table['is_current']]['current_lead_time'].iloc[0]
        fig_sim.add_hline(
            y=current_baseline,
            line_dash="dot",
            line_color="#DC2626" if not is_dark else "#F87171",
            line_width=2,
            annotation_text=f"Current Baseline ({current_baseline:.2f} Days)",
            annotation_position="top right"
        )
        fig_sim.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=350,
            showlegend=False,
            margin=dict(l=15, r=15, t=55, b=35),
            title={
                'text': f"Predicted Lead Time Across Plants: {selected_product}",
                'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
                'x': 0.01,
                'y': 0.96
            },
            xaxis=dict(showgrid=False, linecolor=border_color, tickfont=dict(color=text_secondary, size=10), title=""),
            yaxis=dict(showgrid=True, gridcolor=grid_color, linecolor=border_color, tickfont=dict(color=text_secondary, size=10), title="Lead Time (Days)")
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    with col_t1_right:
        st.markdown("#### Operational Impact Summary")
        st.dataframe(
            sim_table[['candidate_factory', 'simulated_lead_time', 'lead_reduction_pct', 'simulated_distance_km', 'freight_savings']],
            column_config={
                'candidate_factory': "Plant",
                'simulated_lead_time': st.column_config.NumberColumn("Lead (d)", format="%.2f"),
                'lead_reduction_pct': st.column_config.NumberColumn("Gain %", format="%+.1f%%"),
                'simulated_distance_km': st.column_config.NumberColumn("Distance (km)", format="%.0f"),
                'freight_savings': st.column_config.NumberColumn("Freight Impact", format="$%+.2f")
            },
            hide_index=True,
            use_container_width=True
        )

# ----------------- TAB 2: SPATIAL REASSIGNMENT MATRIX -----------------
with tab2:
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        prod_scenarios = scenarios_df[scenarios_df['Product'] == selected_product].sort_values(by='Distance_Reduction_Pct', ascending=False)
        fig_dist = px.bar(
            prod_scenarios,
            x='Candidate_Factory',
            y='Distance_Reduction_Pct',
            color='Distance_Reduction_Pct',
            color_continuous_scale=[[0.0, '#E8DEC8' if not is_dark else '#2A1F18'], [1.0, amber_accent]],
            text=prod_scenarios['Distance_Reduction_Pct'].apply(lambda x: f"{x:+.1f}%"),
            title=f"Transit Distance Variance by Candidate Plant (% vs Current)"
        )
        fig_dist.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=350,
            margin=dict(l=15, r=15, t=55, b=45),
            title={
                'text': f"Distance Variance vs Current Baseline: {selected_product}",
                'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
                'x': 0.01,
                'y': 0.96
            },
            xaxis=dict(title="", linecolor=border_color, tickfont=dict(color=text_secondary, size=10)),
            yaxis=dict(title="Distance Reduction (%)", gridcolor=grid_color, tickfont=dict(color=text_secondary, size=10))
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_w2:
        fig_scatter = px.scatter(
            scenarios_df,
            x='Distance_Reduction_Pct',
            y='Lead_Time_Reduction_Pct',
            color='Candidate_Factory',
            hover_name='Product',
            size='Order_Count',
            title="Catalog-Wide Spatial Efficiency: Distance Reduction vs Lead Time Gain",
            color_discrete_sequence=['#C88A35', '#2B1810', '#1E5238', '#A82828', '#64748B'] if not is_dark else ['#E5B066', '#A3773E', '#34D399', '#F87171', '#94A3B8']
        )
        fig_scatter.add_hline(y=0, line_dash="dash", line_color=border_color)
        fig_scatter.add_vline(x=0, line_dash="dash", line_color=border_color)
        fig_scatter.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=350,
            # Legend positioned cleanly below so it NEVER collides with title
            margin=dict(l=15, r=15, t=55, b=65),
            title={
                'text': "Catalog-Wide Spatial Efficiency: Distance vs Lead Time Gain",
                'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
                'x': 0.01,
                'y': 0.96
            },
            xaxis=dict(title="Distance Reduction (%)", gridcolor=grid_color, tickfont=dict(color=text_secondary, size=10)),
            yaxis=dict(title="Lead Time Reduction (%)", gridcolor=grid_color, tickfont=dict(color=text_secondary, size=10)),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                font=dict(size=9.5, color=text_secondary)
            )
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------- TAB 3: PRESCRIPTIVE RECOMMENDATIONS -----------------
with tab3:
    st.markdown(f"#### Pareto-Optimal Factory Reassignments (Weights: Speed {speed_weight*100:.0f}% / Margin {profit_weight*100:.0f}%)")
    top_recs = get_top_n_recommendations(scenarios_df, top_n=8, weight_speed=speed_weight, weight_profit=profit_weight)
    
    st.dataframe(
        top_recs[['Product', 'Current_Factory', 'Candidate_Factory', 'Current_Lead_Time', 'Simulated_Lead_Time', 'Lead_Time_Reduction_Pct', 'Estimated_Freight_Savings', 'utility_score']],
        column_config={
            'Current_Lead_Time': st.column_config.NumberColumn("Current (d)", format="%.2f"),
            'Simulated_Lead_Time': st.column_config.NumberColumn("Optimized (d)", format="%.2f"),
            'Lead_Time_Reduction_Pct': st.column_config.NumberColumn("Lead Gain", format="%+.1f%%"),
            'Estimated_Freight_Savings': st.column_config.NumberColumn("Freight Savings", format="$%+.2f"),
            'utility_score': st.column_config.ProgressColumn("Pareto Score", min_value=0, max_value=100, format="%.1f")
        },
        hide_index=True,
        use_container_width=True
    )

    st.markdown(f"""
    <div class="insight-card">
        <div class="insight-title">Executive Strategy: The Memphis Mid-South Consolidation</div>
        <div class="insight-text">
            Reassigning high-volume product lines like <b>Wonka Bar - Milk Chocolate</b> (currently at Wicked Choccy's, Savannah GA) to <b>The Other Factory in Memphis, TN</b> captures significant geographic centrality. Memphis reduces trans-continental cross-shipping distances by an average of <b>680 km per order</b>, delivering an 18.3% fulfillment speed improvement without requiring manufacturing expansion.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- TAB 4: MARGIN PROTECTION & CLUSTERS -----------------
with tab4:
    col_c1, col_c2 = st.columns([1, 1])
    with col_c1:
        st.markdown("#### Scenario Risk Profile")
        risk_counts = ranked_scenarios['reallocation_status'].value_counts().reset_index()
        risk_counts.columns = ['Status', 'Count']
        fig_risk = px.pie(
            risk_counts,
            names='Status',
            values='Count',
            color='Status',
            color_discrete_map={
                'Optimal / Gain': '#1E5238' if not is_dark else '#34D399',
                'Neutral / Marginal': '#C88A35' if not is_dark else '#E5B066',
                'High Risk (Erosion)': '#A82828' if not is_dark else '#F87171'
            },
            hole=0.5
        )
        fig_risk.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            height=300,
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.15,
                xanchor="center",
                x=0.5,
                font=dict(size=10, color=text_secondary)
            )
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_c2:
        st.markdown("#### Route Archetype Clusters (K-Means)")
        cluster_df = analyze_route_clusters(df_clean)
        st.dataframe(
            cluster_df[['cluster_name', 'order_count', 'avg_distance_km', 'avg_lead_time', 'total_profit']],
            column_config={
                'cluster_name': "Route Archetype",
                'order_count': st.column_config.NumberColumn("Volume", format="%d"),
                'avg_distance_km': st.column_config.NumberColumn("Mean Dist", format="%.0f km"),
                'avg_lead_time': st.column_config.NumberColumn("Mean Lead", format="%.2fd"),
                'total_profit': st.column_config.NumberColumn("Total Margin", format="$%.2f")
            },
            hide_index=True,
            use_container_width=True
        )

    st.markdown("#### Predictive Regressor Validation Metrics")
    b_df = pd.DataFrame(benchmarks).T
    st.dataframe(b_df.style.format("{:.4f}").highlight_min(subset=['RMSE', 'MAE'], color='#065F46' if is_dark else '#D1FAE5').highlight_max(subset=['R2'], color='#065F46' if is_dark else '#D1FAE5'), use_container_width=True)

# ----------------- TAB 5: CONTINENTAL NETWORK TOPOLOGY -----------------
with tab5:
    fac_data = []
    for fname, (flat, flon) in FACTORY_COORDINATES.items():
        prods = [p for p, f in PRODUCT_FACTORY_MAPPING.items() if f == fname]
        fac_data.append({
            'Factory': fname,
            'Latitude': flat,
            'Longitude': flon,
            'Products_Made': len(prods),
            'Product_List': ", ".join(prods)
        })
    f_df = pd.DataFrame(fac_data)

    fig_network = px.scatter_geo(
        f_df,
        lat='Latitude',
        lon='Longitude',
        hover_name='Factory',
        hover_data={'Products_Made': True, 'Product_List': True, 'Latitude': False, 'Longitude': False},
        size='Products_Made',
        title="Nassau Candy 5 Manufacturing Plants Network (Continental US)",
        projection="albers usa",
        color='Factory',
        color_discrete_sequence=['#C88A35', '#2B1810', '#1E5238', '#A82828', '#64748B'] if not is_dark else ['#E5B066', '#A3773E', '#34D399', '#F87171', '#94A3B8']
    )
    fig_network.update_traces(marker=dict(symbol='square', size=14, line=dict(width=1.5, color='#FFFFFF' if not is_dark else '#120E0B')))
    fig_network.update_layout(
        height=450,
        margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        title={
            'text': "Nassau Candy 5 Manufacturing Plants Network (Continental US)",
            'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
            'x': 0.01,
            'y': 0.96
        },
        geo=dict(
            landcolor=map_land,
            lakecolor=map_ocean,
            coastlinecolor=map_coast,
            countrycolor=map_coast
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color=text_secondary)
        )
    )
    st.plotly_chart(fig_network, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(f"""
<div style="display:flex; justify-content:space-between; font-size:11px; color:{text_secondary}; font-family:'JetBrains Mono', monospace; flex-wrap:wrap; gap:8px;">
    <span>NASSAU CANDY DISTRIBUTOR // SUPPLY CHAIN OPTIMIZATION PLATFORM</span>
    <span>DECISION INTELLIGENCE SYSTEM // UNIFIED MENTOR RESEARCH</span>
</div>
""", unsafe_allow_html=True)
