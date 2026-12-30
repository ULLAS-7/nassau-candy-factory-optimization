# Executive Summary: Factory Reallocation & Shipping Optimization System
**Target Audience:** Executive Leadership, Plant Managers, & Supply Chain Directors  
**Organization:** Nassau Candy Distributor | Unified Mentor Internship  
**Reporting Period:** Fiscal 2026

---

### 1. Executive Brief
Nassau Candy Distributor is a premier North American confectionery manufacturer producing beloved product lines including the *Wonka Bar* collection, *Laffy Taffy*, *SweeTARTS*, and *Nerds*. The enterprise operates five manufacturing plants nationwide. However, products are currently assigned to factories using static rules and legacy processes. This project introduces a predictive decision intelligence system that:
- Forecasts shipping lead times to within about a day on average.
- Identifies distribution bottlenecks and long-haul inefficiencies.
- Ranks factory-product reassignments by lead time and estimated freight savings.

---

### 2. Core Operational Diagnoses

1. **Long Average Shipping Distances**:
   - The average shipping distance across all customer shipments is **1,977 km**.
   - Key high-volume lines like *Wonka Bar - Milk Chocolate* (produced in Savannah, GA) and *Wonka Bar - Nutty Crunch Surprise* (produced in Casa Grande, AZ) average more than 1,800 km per shipment, because their plants sit at the edges of the country.

2. **Distribution Corridor Bottlenecks**:
   - Unsupervised clustering categorized order flows into four archetypes.
   - **Cluster 0 (Long-Haul Cross-Country)** represents **30.1% of order lines** but accounts for **48.0% of all transport distance**, averaging **3,152 km** and **4.74 days**.

3. **Predictive Capability**:
   - Our trained regression model predicts shipping lead times with a **Mean Absolute Error of 0.92 days** and explains **62.7% of lead-time variance**.
   - Ship mode drives lead time. Distance has almost no effect on it in this dataset (correlation 0.004).

---

### 3. Optimization Results & Top Reallocation Recommendations

Using the simulation engine (60% speed / 40% profit weighting) and taking the best move for each product:
- **Shipping distance**: **25.2% shorter**, weighted by order count.
- **Predicted lead time**: **0.13% shorter**, effectively unchanged. Reallocation is a freight decision here, not a speed decision.
- **Estimated freight savings**: about **$2,000** across the dataset, at an assumed $0.04 per km per 100 orders.

| Priority | Product Name | Current Factory | Recommended Factory | Distance Cut | Km Saved per Order | Lead Gain |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| **#1** | **Wonka Bar - Scrumdiddlyumptious** | Lot's O' Nuts (Casa Grande, AZ) | **Secret Factory (Rock Island, IL)** | **27.8%** | 579 km | 0.15% |
| **#2** | **Wonka Bar - Fudge Mallows** | Lot's O' Nuts (Casa Grande, AZ) | **Secret Factory (Rock Island, IL)** | **29.6%** | 625 km | 0.16% |
| **#3** | **Wonka Bar - Nutty Crunch Surprise** | Lot's O' Nuts (Casa Grande, AZ) | **Secret Factory (Rock Island, IL)** | **29.1%** | 604 km | 0.15% |
| **#4** | **Wonka Bar - Triple Dazzle Caramel** | Wicked Choccy's (Savannah, GA) | **Secret Factory (Rock Island, IL)** | **20.5%** | 387 km | 0.10% |
| **#5** | **Wonka Bar - Milk Chocolate** | Wicked Choccy's (Savannah, GA) | **Secret Factory (Rock Island, IL)** | **19.7%** | 362 km | 0.09% |

These five lines carry 9,842 of the 10,192 analysed order lines (96.6%).

---

### 4. Interactive Decision Support Platform
To empower operational leaders, we deployed an interactive Streamlit application containing:
- **Factory Optimization Simulator**: Select any product to view live predicted lead times across all five manufacturing plants.
- **What-If Scenario Analysis**: Interactive scatter and bar plots comparing distance vs lead-time changes.
- **Recommendation Dashboard**: Real-time ranked suggestions with adjustable speed vs. profit priority sliders.
- **Risk & Impact Panel**: A breakdown of scenarios that add distance, plus the K-Means route clusters.

---

### 5. Suggested Next Steps
1. **Check capacity first**: All five high-volume lines point to *Secret Factory*. The dataset has no plant capacity or retooling cost, so confirm how much Rock Island could absorb.
2. **Trial one line**: Move part of *Wonka Bar - Scrumdiddlyumptious*, the largest estimated freight saving, and compare real carrier invoices with the $0.04 assumption.
3. **Treat speed separately**: To shorten lead times, look at the ship mode mix. Changing plants won't do it.
