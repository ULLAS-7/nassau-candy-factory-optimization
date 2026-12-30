"""
Nassau Candy Distributor | Factory Reallocation & Shipping Optimization Platform
Decision Intelligence & Spatial Network Optimization System
Developed for Unified Mentor Data Science Internship
Features authentic GlassyUI glassmorphism design (inspired by alexburlis/glassyui)
with hardware-accelerated backdrop blur, specular rims, and adaptive Light/Dark themes.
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

# ----------------- SIDEBAR THEME SWITCHER -----------------
st.sidebar.markdown("### OPTIMIZATION PARAMETERS")
theme_choice = st.sidebar.radio(
    "Interface Theme",
    ["☀️ Glassy Parchment", "🌙 Glassy Espresso"],
    index=0,
    horizontal=True,
    help="Toggle between artisanal parchment glass and deep roasted espresso glass."
)
is_dark = ("Espresso" in theme_choice or "Dark" in theme_choice)

# ----------------- GLASSYUI TOKENS FOR CONFECTIONERY DESIGN -----------------
if is_dark:
    # Deep Roasted Espresso Glass
    mesh_bg = """
        radial-gradient(at 10% 10%, rgba(90, 48, 26, 0.45) 0px, transparent 50%),
        radial-gradient(at 90% 90%, rgba(200, 138, 53, 0.28) 0px, transparent 50%),
        radial-gradient(at 50% 50%, rgba(42, 29, 21, 0.35) 0px, transparent 60%),
        #0F0B08
    """
    glass_card_bg = "rgba(30, 20, 15, 0.65)"
    glass_card_border = "1px solid rgba(229, 176, 102, 0.22)"
    glass_card_shadow = "0 8px 32px 0 rgba(0, 0, 0, 0.45), inset 0 1px 1px 0 rgba(255, 255, 255, 0.12)"
    glass_header_bg = "rgba(22, 14, 10, 0.80)"
    glass_header_border = "1px solid rgba(200, 138, 53, 0.45)"
    text_primary = "#FAF7F2"
    text_secondary = "#B8A89A"
    amber_accent = "#E5B066"
    tab_active_bg = "rgba(229, 176, 102, 0.25)"
    tab_active_border = "1px solid #E5B066"
    tab_active_text = "#E5B066"
    grid_color = "#2E211A"
    border_color = "#4A382C"
    table_filter = "invert(1) hue-rotate(180deg)"
    map_land = "#1E1712"
    map_ocean = "#0D0907"
    map_coast = "#4A382C"
    delta_gain_bg = "rgba(6, 78, 59, 0.45)"
    delta_gain_border = "1px solid rgba(52, 211, 153, 0.4)"
    delta_gain_text = "#6EE7B7"
    delta_neu_bg = "rgba(120, 53, 15, 0.45)"
    delta_neu_border = "1px solid rgba(251, 191, 36, 0.4)"
    delta_neu_text = "#FCD34D"
else:
    # Luminous Honey Parchment Glass
    mesh_bg = """
        radial-gradient(at 10% 5%, rgba(254, 243, 199, 0.70) 0px, transparent 55%),
        radial-gradient(at 90% 95%, rgba(234, 217, 196, 0.70) 0px, transparent 50%),
        radial-gradient(at 50% 50%, rgba(245, 235, 224, 0.60) 0px, transparent 50%),
        #FAF7F2
    """
    glass_card_bg = "rgba(255, 255, 255, 0.68)"
    glass_card_border = "1px solid rgba(255, 255, 255, 0.90)"
    glass_card_shadow = "0 8px 32px 0 rgba(28, 19, 14, 0.08), inset 0 1px 1px 0 rgba(255, 255, 255, 0.95)"
    glass_header_bg = "rgba(28, 19, 14, 0.92)"
    glass_header_border = "1px solid rgba(200, 138, 53, 0.65)"
    text_primary = "#1C130E"
    text_secondary = "#786858"
    amber_accent = "#C88A35"
    tab_active_bg = "rgba(28, 19, 14, 0.90)"
    tab_active_border = "1px solid #1C130E"
    tab_active_text = "#FFFFFF"
    grid_color = "#E8DEC8"
    border_color = "#D6C7AE"
    table_filter = "none"
    map_land = "#FDFBF7"
    map_ocean = "#E0F2FE"
    map_coast = "#CBD5E1"
    delta_gain_bg = "rgba(232, 245, 233, 0.85)"
    delta_gain_border = "1px solid #A5D6A7"
    delta_gain_text = "#1B5E20"
    delta_neu_bg = "rgba(255, 248, 225, 0.85)"
    delta_neu_border = "1px solid #FFE082"
    delta_neu_text = "#E65100"

FONT_SERIF = "'Fraunces', 'Cinzel', Georgia, serif"
FONT_SANS = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif"
FONT_MONO = "'JetBrains Mono', 'Space Grotesk', monospace"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: {FONT_SANS};
        color: {text_primary} !important;
        background: {mesh_bg} !important;
        background-attachment: fixed !important;
    }}

    /* Streamlit toolbar follows the active theme */
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    [data-testid="stHeader"] * {{
        color: {text_primary} !important;
    }}
    [data-testid="stToolbarActionButtonIcon"] {{
        filter: {'invert(1)' if is_dark else 'none'};
    }}

    /* Glassy Sidebar */
    [data-testid="stSidebar"] {{
        background: {glass_card_bg} !important;
        backdrop-filter: blur(18px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
        border-right: {glass_card_border} !important;
        box-shadow: {glass_card_shadow} !important;
    }}

    /* Theme-aware text for sidebar headings, widget labels, radio options and slider values */
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h5,
    [data-testid="stMain"] h4,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stRadio"] label p,
    [data-testid="stCaptionContainer"] p,
    [data-testid="stSliderThumbValue"],
    [data-testid="stSliderTickBar"] {{
        color: {text_primary} !important;
    }}
    [data-testid="stWidgetLabel"] svg {{
        stroke: {text_secondary} !important;
    }}

    /* Theme-aware dataframes */
    [data-testid="stDataFrameResizable"] {{
        filter: {table_filter};
    }}

    /* Top Glassy Confectionery Header */
    .glass-cacao-header {{
        background: {glass_header_bg};
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: {glass_header_border};
        border-bottom: 3px solid {amber_accent};
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.28), inset 0 1px 1px 0 rgba(255, 255, 255, 0.2);
        padding: 16px 22px;
        border-radius: 8px;
        margin-bottom: 20px;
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
    .glass-cacao-chip {{
        background: rgba(200, 138, 53, 0.22);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(229, 176, 102, 0.5);
        color: #FDF3E7;
        font-size: 10.5px;
        padding: 3px 9px;
        border-radius: 4px;
        font-family: {FONT_MONO};
        white-space: nowrap;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.15);
    }}

    /* Glassy Metric Tiles */
    .glass-metric-tile {{
        background: {glass_card_bg};
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: {glass_card_border};
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: {glass_card_shadow};
        min-width: 0;
        overflow: hidden;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .glass-metric-tile:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 36px 0 rgba(28, 19, 14, 0.18), inset 0 1px 1px 0 rgba(255, 255, 255, 0.3);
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
        font-size: 27px;
        font-weight: 800;
        color: {text_primary};
        font-family: {FONT_MONO};
        letter-spacing: -0.5px;
        line-height: 1.1;
    }}
    .glass-metric-delta {{
        font-size: 9.5px;
        font-weight: 700;
        padding: 2.5px 7px;
        border-radius: 4px;
        display: inline-block;
        margin-top: 6px;
        font-family: {FONT_MONO};
        white-space: nowrap;
    }}
    .delta-gain {{
        background: {delta_gain_bg};
        border: {delta_gain_border};
        color: {delta_gain_text};
    }}
    .delta-neutral {{
        background: {delta_neu_bg};
        border: {delta_neu_border};
        color: {delta_neu_text};
    }}

    /* Glassy Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        background: {glass_card_bg};
        backdrop-filter: blur(12px) saturate(180%);
        -webkit-backdrop-filter: blur(12px) saturate(180%);
        border: {glass_card_border};
        border-radius: 8px;
        padding: 4px 6px;
        gap: 6px;
        box-shadow: {glass_card_shadow};
        flex-wrap: wrap;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 38px;
        border-radius: 6px;
        padding: 0 14px;
        color: {text_secondary} !important;
        font-weight: 600;
        font-size: 12.5px;
        letter-spacing: 0.2px;
        background: transparent;
        border: none;
        transition: all 0.2s ease;
    }}
    .stTabs [aria-selected="true"] {{
        background: {tab_active_bg} !important;
        border: {tab_active_border} !important;
        color: {tab_active_text} !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15) !important;
    }}

    /* Glassy Insight Card */
    .glass-insight-card {{
        background: {glass_card_bg};
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: {glass_card_border};
        border-left: 4px solid {amber_accent};
        padding: 16px 20px;
        border-radius: 8px;
        margin: 16px 0;
        box-shadow: {glass_card_shadow};
        min-width: 0;
    }}
    .insight-title {{
        font-family: {FONT_SERIF};
        font-size: 13.5px;
        font-weight: 700;
        color: {text_primary};
        margin-bottom: 5px;
    }}
    .insight-text {{
        font-size: 12.5px;
        color: {text_secondary};
        line-height: 1.6;
    }}

    /* Glassy Button */
    .stButton > button {{
        background: {glass_card_bg} !important;
        backdrop-filter: blur(12px) !important;
        -webkit-backdrop-filter: blur(12px) !important;
        border: 1px solid rgba(200, 138, 53, 0.5) !important;
        color: {text_primary} !important;
        font-weight: 700 !important;
        font-size: 12px !important;
        letter-spacing: 0.8px !important;
        border-radius: 6px !important;
        padding: 10px 20px !important;
        box-shadow: 0 4px 16px 0 rgba(200, 138, 53, 0.2), inset 0 1px 1px 0 rgba(255, 255, 255, 0.25) !important;
        transition: all 0.25s ease !important;
    }}
    .stButton > button:hover {{
        background: rgba(200, 138, 53, 0.85) !important;
        color: #FFFFFF !important;
        box-shadow: 0 6px 20px 0 rgba(200, 138, 53, 0.45) !important;
        transform: translateY(-1px) !important;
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
<div class="glass-cacao-header">
    <div>
        <div class="cacao-title">NASSAU CANDY DISTRIBUTOR</div>
        <div class="cacao-subtitle">FACTORY REALLOCATION &amp; SHIPPING OPTIMIZATION RECOMMENDATION SYSTEM</div>
    </div>
    <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
        <span class="glass-cacao-chip">5 MANUFACTURING PLANTS</span>
        <span class="glass-cacao-chip">15 PRODUCT LINES</span>
        <span class="glass-cacao-chip">10,194 SHIPMENT LOGS</span>
        <span class="glass-cacao-chip">HAVERSINE SPATIAL ENGINE</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown(f"<p style='font-size:11px; color:{text_secondary};'>Configure target confectionery product and spatial priorities.</p>", unsafe_allow_html=True)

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

# ----------------- EXECUTIVE GLASSY KPI STRIP -----------------
col_k1, col_k2, col_k3, col_k4 = st.columns(4)

with col_k1:
    st.markdown(f"""
    <div class="glass-metric-tile">
        <div class="metric-tile-label">Shipping Distance Cut</div>
        <div class="metric-tile-value">{kpis['distance_reduction_pct']:.1f}%</div>
        <span class="glass-metric-delta delta-gain">BEST MOVE PER PRODUCT</span>
    </div>
    """, unsafe_allow_html=True)

with col_k2:
    st.markdown(f"""
    <div class="glass-metric-tile">
        <div class="metric-tile-label">Predicted Lead Time Gain</div>
        <div class="metric-tile-value">{kpis['lead_reduction_pct']:.2f}%</div>
        <span class="glass-metric-delta delta-neutral">MODEL ERROR ±{benchmarks['Linear Regression']['MAE']:.2f} DAYS</span>
    </div>
    """, unsafe_allow_html=True)

with col_k3:
    st.markdown(f"""
    <div class="glass-metric-tile">
        <div class="metric-tile-label">Est. Freight Savings</div>
        <div class="metric-tile-value">${kpis['freight_savings']:,.0f}</div>
        <span class="glass-metric-delta delta-gain">AT $0.04 PER KM / 100 ORDERS</span>
    </div>
    """, unsafe_allow_html=True)

with col_k4:
    st.markdown(f"""
    <div class="glass-metric-tile">
        <div class="metric-tile-label">Reallocation Scope</div>
        <div class="metric-tile-value">{kpis['improvable_products_count']}/{kpis['total_products_count']}</div>
        <span class="glass-metric-delta delta-neutral">{kpis['recommendation_coverage_pct']:.0f}% CATALOG COVERAGE</span>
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
    <div class="glass-insight-card">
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
            font=dict(family=FONT_SANS, color=text_primary),
            showlegend=False,
            margin=dict(l=60, r=15, t=55, b=35),
            title={
                'text': f"Predicted Lead Time Across Plants: {selected_product}",
                'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
                'x': 0.01,
                'y': 0.96
            },
            xaxis=dict(showgrid=False, linecolor=border_color, tickfont=dict(color=text_secondary, size=10), title=""),
            yaxis=dict(showgrid=True, gridcolor=grid_color, linecolor=border_color, tickfont=dict(color=text_secondary, size=10), title="Lead Time (Days)")
        )
        st.plotly_chart(fig_sim, use_container_width=True, theme=None)

    with col_t1_right:
        st.markdown("#### Operational Impact Summary")
        st.dataframe(
            sim_table[['candidate_factory', 'simulated_lead_time', 'lead_reduction_pct', 'simulated_distance_km', 'freight_savings']],
            column_config={
                'candidate_factory': "Plant",
                'simulated_lead_time': st.column_config.NumberColumn("Lead (d)", format="%.2f"),
                'lead_reduction_pct': st.column_config.NumberColumn("Gain %", format="%+.2f%%"),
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
            font=dict(family=FONT_SANS, color=text_primary),
            margin=dict(l=65, r=15, t=55, b=45),
            coloraxis_showscale=False,
            title={
                'text': f"Distance Variance vs Current Baseline: {selected_product}",
                'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
                'x': 0.01,
                'y': 0.96
            },
            xaxis=dict(title="", linecolor=border_color, tickfont=dict(color=text_secondary, size=10)),
            yaxis=dict(title="Distance Reduction (%)", gridcolor=grid_color, tickfont=dict(color=text_secondary, size=10))
        )
        st.plotly_chart(fig_dist, use_container_width=True, theme=None)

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
            font=dict(family=FONT_SANS, color=text_primary),
            # Legend positioned cleanly below so it NEVER collides with title
            margin=dict(l=65, r=15, t=55, b=95),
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
                y=-0.34,
                title_text="",
                xanchor="center",
                x=0.5,
                font=dict(size=9.5, color=text_secondary)
            )
        )
        st.plotly_chart(fig_scatter, use_container_width=True, theme=None)

# ----------------- TAB 3: PRESCRIPTIVE RECOMMENDATIONS -----------------
with tab3:
    st.markdown(f"#### Pareto-Optimal Factory Reassignments (Weights: Speed {speed_weight*100:.0f}% / Margin {profit_weight*100:.0f}%)")
    top_recs = get_top_n_recommendations(scenarios_df, top_n=8, weight_speed=speed_weight, weight_profit=profit_weight)
    
    st.dataframe(
        top_recs[['Product', 'Current_Factory', 'Candidate_Factory', 'Order_Count', 'Distance_Reduction_Pct', 'Lead_Time_Reduction_Pct', 'Estimated_Freight_Savings', 'utility_score']],
        column_config={
            'Current_Factory': "Current Plant",
            'Candidate_Factory': "Recommended Plant",
            'Order_Count': st.column_config.NumberColumn("Orders", format="%d"),
            'Distance_Reduction_Pct': st.column_config.NumberColumn("Distance Cut", format="%.1f%%"),
            'Lead_Time_Reduction_Pct': st.column_config.NumberColumn("Lead Gain", format="%+.2f%%"),
            'Estimated_Freight_Savings': st.column_config.NumberColumn("Freight Savings", format="$%+.2f"),
            'utility_score': st.column_config.ProgressColumn("Pareto Score", min_value=0, max_value=100, format="%.1f")
        },
        hide_index=True,
        use_container_width=True
    )

    lead_move = top_recs.sort_values('Estimated_Freight_Savings', ascending=False).iloc[0]
    same_plant = top_recs[(top_recs['Candidate_Factory'] == lead_move['Candidate_Factory']) & (top_recs['Order_Count'] >= 100)]
    km_saved = lead_move['Current_Distance_KM'] - lead_move['Simulated_Distance_KM']
    st.markdown(f"""
    <div class="glass-insight-card">
        <div class="insight-title">Where the Volume Is: {lead_move['Candidate_Factory']}</div>
        <div class="insight-text">
            The largest freight saving comes from moving <b>{lead_move['Product']}</b> from {lead_move['Current_Factory']} to <b>{lead_move['Candidate_Factory']}</b>. That cuts the average shipment by <b>{km_saved:,.0f} km ({lead_move['Distance_Reduction_Pct']:.1f}%)</b>, while predicted lead time changes by only {lead_move['Lead_Time_Reduction_Pct']:.2f}%. At these weights, {len(same_plant)} product line(s) with 100+ orders point to the same plant, covering {same_plant['Order_Count'].sum():,} orders. Plant capacity and retooling cost aren't in the dataset, so check both before acting.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- TAB 4: MARGIN PROTECTION & CLUSTERS -----------------
with tab4:
    col_c1, col_c2 = st.columns([1, 1])
    with col_c1:
        st.markdown("#### Scenario Risk Profile")
        risk_counts = ranked_scenarios.loc[~ranked_scenarios['Is_Current'], 'reallocation_status'].value_counts().reset_index()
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
            font=dict(family=FONT_SANS, color=text_primary),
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
        st.plotly_chart(fig_risk, use_container_width=True, theme=None)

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
    st.dataframe(b_df.style.format("{:.4f}").highlight_min(subset=['RMSE', 'MAE'], color='#D1FAE5').highlight_max(subset=['R2'], color='#D1FAE5'), use_container_width=True)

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
        font=dict(family=FONT_SANS, color=text_primary),
        margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        title={
            'text': "Nassau Candy 5 Manufacturing Plants Network (Continental US)",
            'font': {'family': FONT_SANS, 'size': 13, 'color': text_primary},
            'x': 0.01,
            'y': 0.96
        },
        geo=dict(
            bgcolor='rgba(0,0,0,0)',
            showland=True,
            landcolor=map_land,
            showlakes=True,
            lakecolor=map_ocean,
            showsubunits=True,
            subunitcolor=map_coast,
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
    st.plotly_chart(fig_network, use_container_width=True, theme=None)

# Footer
st.markdown("---")
st.markdown(f"""
<div style="display:flex; justify-content:space-between; font-size:11px; color:{text_secondary}; font-family:'JetBrains Mono', monospace; flex-wrap:wrap; gap:8px;">
    <span>NASSAU CANDY DISTRIBUTOR // SUPPLY CHAIN OPTIMIZATION PLATFORM</span>
    <span>GLASSYUI ENGINE // UNIFIED MENTOR RESEARCH</span>
</div>
""", unsafe_allow_html=True)
