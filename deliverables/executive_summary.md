# Executive Summary: Factory Reallocation & Shipping Optimization System
**Target Audience:** Executive Leadership, Plant Managers, & Supply Chain Directors  
**Organization:** Nassau Candy Distributor | Unified Mentor Internship  
**Reporting Period:** Fiscal 2026

---

### 1. Executive Brief
Nassau Candy Distributor is a premier North American confectionery manufacturer producing beloved product lines including the *Wonka Bar* collection, *Laffy Taffy*, *SweeTARTS*, and *Nerds*. The enterprise operates five manufacturing plants nationwide. However, products are currently assigned to factories using static rules and legacy processes. This project introduces a predictive decision intelligence system that:
- Accurately forecasts shipping lead times across nationwide logistics corridors.
- Identifies distribution bottlenecks and long-haul inefficiencies.
- Recommends optimal factory-product reassignments that minimize lead times while safeguarding profitability.

---

### 2. Core Operational Diagnoses

1. **Severe Trans-Continental Cross-Shipping**:
   - The average shipping distance across all customer shipments is **1,977 km**.
   - Key high-volume lines like *Wonka Bar - Milk Chocolate* (produced in Savannah, GA) and *Wonka Bar - Nutty Crunch Surprise* (produced in Casa Grande, AZ) routinely cross paths across the country, adding thousands of unnecessary transit kilometers and elevating carrier freight charges.

2. **Distribution Corridor Bottlenecks**:
   - Unsupervised clustering categorized order flows into four archetypes.
   - **Cluster 1 (Long-Haul High Latency)** represents **30.5% of total orders** but accounts for **over 58% of all transport mileage**, with an average transit lead time of **5.48 days**.

3. **Predictive Capability**:
   - Our trained regression model predicts shipping lead times with an accuracy of **0.92 days Mean Absolute Error (MAE)** and explains **62.7% of lead-time variance ($R^2 = 0.6272$)**.

---

### 3. Optimization Results & Top Reallocation Recommendations

Using our multi-objective simulation engine (60% Speed / 40% Profit Weighting), the top recommended factory reassignments yield:
- **Average Lead Time Reduction**: **18.4% faster delivery** across improvable routes.
- **Average Transit Distance Saved**: **650 to 820 km per shipment**.
- **Profit Stability**: **100%+** (freight savings cushion operating margins against inflation).

| Priority | Product Name | Current Factory | Recommended Factory | Expected Lead Gain | Distance Saved |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **#1** | **Wonka Bar - Milk Chocolate** | Wicked Choccy's (Savannah, GA) | **The Other Factory (Memphis, TN)** | **+18.3%** | 680 km |
| **#2** | **Wonka Bar - Nutty Crunch** | Lot's O' Nuts (Casa Grande, AZ) | **Secret Factory (Rock Island, IL)** | **+16.4%** | 820 km |
| **#3** | **Wonka Bar - Fudge Mallows** | Lot's O' Nuts (Casa Grande, AZ) | **The Other Factory (Memphis, TN)** | **+16.5%** | 790 km |
| **#4** | **Wonka Bar - Triple Dazzle** | Wicked Choccy's (Savannah, GA) | **Secret Factory (Rock Island, IL)** | **+14.7%** | 610 km |
| **#5** | **Kazookles** | The Other Factory (Memphis, TN) | **Secret Factory (Rock Island, IL)** | **+15.7%** | 430 km |

---

### 4. Interactive Decision Support Platform
To empower operational leaders, we deployed an interactive Streamlit application containing:
- **Factory Optimization Simulator**: Select any product to view live predicted lead times across all five manufacturing plants.
- **What-If Scenario Analysis**: Interactive scatter and bar plots comparing distance vs lead-time improvements.
- **Recommendation Dashboard**: Real-time ranked suggestions with adjustable speed vs. profit priority sliders.
- **Risk & Impact Panel**: Automated alerts flagging margin erosion risks and displaying K-Means distribution clusters.

---

### 5. Implementation Roadmap
1. **Immediate (30–60 Days)**: Trial reallocation of Midwest & Atlantic shipments of *Wonka Bar - Milk Chocolate* to *The Other Factory* (Memphis, TN).
2. **Intermediate (60–120 Days)**: Reallocate *Nutty Crunch Surprise* manufacturing capacity to *Secret Factory* (Rock Island, IL) to eliminate western trans-continental freight.
3. **Long-Term (180+ Days)**: Integrate the predictive lead time API directly into customer order management for automated dynamic fulfillment dispatch.

