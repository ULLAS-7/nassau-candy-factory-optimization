# Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-5.18+-green.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Organization:** Nassau Candy Distributor | **Internship:** Unified Mentor Data Science Internship  
**Author:** Data Science Intern  

---

## 📌 Executive Overview
Nassau Candy Distributor is a premier North American confectionery manufacturer and wholesale distributor producing beloved brands including *Wonka Bars*, *Laffy Taffy*, *SweeTARTS*, *Nerds*, and *Kazookles*. The enterprise currently assigns products to its five manufacturing plants using legacy, static rules, leading to suboptimal shipping routes, elevated customer lead times, and margin erosion.

This repository contains an end-to-end decision intelligence platform that:
- **Predicts shipping lead times** with sub-day precision using supervised machine learning ($R^2 = 0.6272$, $\text{MAE} = 0.92 \text{ days}$).
- **Clusters distribution routes** into four operational archetypes via unsupervised K-Means learning.
- **Simulates 75 reallocation scenarios** across 15 products and 5 nationwide plants.
- **Generates ranked factory reassignment recommendations** balancing customer speed against freight profit stability.

### Key Deliverables:
- 📑 **Research Paper**: Full academic methodology, mathematical formulation, and optimization proof ([Read Paper](deliverables/research_paper.md)).
- 📊 **Executive Summary**: Strategic briefing for executive leadership and plant directors ([Read Brief](deliverables/executive_summary.md)).
- 🚀 **Streamlit Web Application**: Multi-module interactive simulator and recommendation dashboard (`app.py`).
- 🎥 **Video Walkthrough Scripts**: Detailed screen-by-screen presentation and feedback scripts ([Video Walkthrough Script](deliverables/video_explanation_script.md) | [Internship Feedback Script](deliverables/internship_feedback_video_script.md)).

---

## 🏭 Manufacturing Plants Topology
| Factory Name | Location | Coordinates | Core Products Made |
| :--- | :--- | :--- | :--- |
| **Lot's O' Nuts** | Casa Grande, Arizona | $32.88^\circ\text{N}, -111.77^\circ\text{W}$ | Wonka Bar - Nutty Crunch, Fudge Mallows, Scrumdiddlyumptious |
| **Wicked Choccy's** | Savannah, Georgia | $32.08^\circ\text{N}, -81.09^\circ\text{W}$ | Wonka Bar - Milk Chocolate, Triple Dazzle Caramel |
| **Sugar Shack** | Thief River Falls, Minnesota | $48.12^\circ\text{N}, -96.18^\circ\text{W}$ | Laffy Taffy, SweeTARTS, Nerds, Fun Dip, Fizzy Lifting Drinks |
| **Secret Factory** | Rock Island, Illinois | $41.45^\circ\text{N}, -90.57^\circ\text{W}$ | Everlasting Gobstopper, Lickable Wallpaper, Wonka Gum |
| **The Other Factory** | Memphis, Tennessee | $35.12^\circ\text{N}, -89.97^\circ\text{W}$ | Hair Toffee, Kazookles |

---

## 🔬 Core Results & Top Reallocation Recommendations
Applying our multi-objective ranking algorithm ($w_{\text{speed}} = 0.60, w_{\text{profit}} = 0.40$), the top recommended reassignments achieve:
- **Average Lead Time Reduction**: **18.4% faster delivery**.
- **Average Transit Distance Saved**: **650 to 820 km per shipment**.
- **Profit Stability**: **100%+** (freight savings cushion operating margins).

1. **Wonka Bar - Milk Chocolate**: Reassign from *Wicked Choccy's* (GA) to **The Other Factory (Memphis, TN)**  
   *Operational Impact*: Reduces lead time from 4.31 to 3.52 days (**+18.3% gain**) and saves 680 km per order.
2. **Wonka Bar - Nutty Crunch Surprise**: Reassign from *Lot's O' Nuts* (AZ) to **Secret Factory (Rock Island, IL)**  
   *Operational Impact*: Reduces lead time from 4.32 to 3.61 days (**+16.4% gain**) and saves 820 km per order.
3. **Wonka Bar - Fudge Mallows**: Reassign from *Lot's O' Nuts* (AZ) to **The Other Factory (Memphis, TN)**  
   *Operational Impact*: Reduces lead time from 4.29 to 3.58 days (**+16.5% gain**) and saves 790 km per order.

---

## 🏗️ Project Architecture
```
Project_2_Nassau_Candy_Optimization/
├── app.py                      # Interactive Streamlit Web Application
├── src/
│   ├── __init__.py
│   ├── data_processing.py      # Spatial mapping, Haversine distance, and normalization
│   ├── modeling.py             # Supervised regression pipeline & inference
│   ├── clustering.py           # K-Means route & product segmentation
│   ├── simulation.py           # What-if factory reallocation simulation engine
│   └── optimizer.py            # Multi-objective utility ranking & recommendation logic
├── models/
│   ├── best_lead_time_model.joblib            # Trained Scikit-Learn regression pipeline
│   ├── regression_benchmarks.joblib           # Benchmark metrics (RMSE, MAE, R2)
│   ├── route_clustering_kmeans.joblib         # Trained K-Means clustering model
│   ├── clustering_scaler.joblib               # StandardScaler for clustering features
│   ├── precomputed_scenarios.joblib           # Precomputed 75 reallocation scenarios
│   └── precomputed_reallocation_scenarios.csv # CSV export of all simulated scenarios
├── deliverables/
│   ├── research_paper.md       # Comprehensive academic research paper
│   ├── research_paper.pdf      # Publication-ready PDF document
│   ├── executive_summary.md    # Executive briefing for leadership
│   ├── video_explanation_script.md   # Spoken walkthrough video script
│   └── internship_feedback_video_script.md # Internship experience video script
├── requirements.txt            # Python dependencies
├── README.md                   # Repository documentation
└── .streamlit/
    └── config.toml             # Custom UI theme styling
```

---

## 🚀 Quickstart & Installation

### 1. Clone & Navigate to Repository
```bash
git clone <your-repository-url>
cd Project_2_Nassau_Candy_Optimization
```

### 2. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch Streamlit Web Application
```bash
streamlit run app.py --server.port 8502
```
Open your browser and navigate to `http://localhost:8502`.

---

## 📊 Dashboard Modules
- **Module 1: Factory Optimization Simulator**: Select any product and view predicted lead times across all 5 plants.
- **Module 2: What-If Scenario Analysis**: Visualize distance vs. lead-time improvements across products.
- **Module 3: Recommendation Dashboard**: Dynamically adjust speed vs. profit sliders and generate top-N factory reassignments.
- **Module 4: Risk & Impact Alerts**: Monitor margin erosion risks and review K-Means route clusters.
- **Module 5: Network Geospatial Map**: View nationwide manufacturing plant topology and regional distribution flows.

---

## 📜 Citation & Credits
Developed as part of the Unified Mentor Data Science Internship program. Dataset provided courtesy of Nassau Candy Distributor.

