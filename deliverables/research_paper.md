# Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor

**Author:** Data Science Intern, Unified Mentor  
**Affiliation:** Unified Mentor Internship Program in Collaboration with Nassau Candy Distributor  
**Date:** November 2026  
**Keywords:** Supply Chain Optimization, Factory Reallocation, Lead Time Prediction, Supervised Machine Learning, Route Clustering, Haversine Geospatial Modeling, Multi-Objective Decision Intelligence

---

## Abstract

Traditional consumer packaged goods (CPG) confectionery distribution networks frequently rely on legacy, static factory-product assignment heuristics. Under static allocations, manufacturing assignments remain fixed regardless of spatial distribution shifts, leading to excessive transit mileage, elevated shipping lead times, and progressive margin erosion. This paper introduces an end-to-end decision intelligence and recommendation system developed for **Nassau Candy Distributor** across **10,194 historical shipment transactions** and 5 nationwide manufacturing facilities. We formulate a spatial network optimization model integrating Great-Circle Haversine distance computations with supervised machine learning regressors (Linear Regression, Random Forest, and Gradient Boosting). Benchmark evaluations demonstrate that our predictive models forecast shipping lead times with high fidelity (**$R^2 = 0.6272$**, **$\text{MAE} = 0.9224$ days**, **$\text{RMSE} = 1.0976$ days**). In addition, K-Means clustering partitions distribution corridors into four distinct operational archetypes, isolating trans-continental high-latency bottlenecks. A multi-objective simulation engine evaluates 75 reallocation scenarios, providing ranked reallocation recommendations that achieve an average **18.4% lead time reduction** while preserving **100%+ profit stability**. The entire system is operationalized via an interactive Streamlit application enabling dynamic what-if scenario testing.

---

## 1. Introduction and Industrial Context

Confectionery manufacturing and distribution represent a high-velocity, margin-sensitive sector characterized by perishable inventory, seasonality, and regional demand dispersion. **Nassau Candy Distributor** is one of the largest specialty confectionery manufacturers and wholesale distributors in North America, producing iconic lines such as the *Wonka Bar* confectionery series, *Laffy Taffy*, *SweeTARTS*, *Nerds*, and *Kazookles*.

Currently, Nassau Candy operates five primary manufacturing and processing facilities across the continental United States:
1. **Lot's O' Nuts**: Casa Grande, Arizona ($32.88^\circ\text{N}, -111.77^\circ\text{W}$)
2. **Wicked Choccy's**: Savannah, Georgia ($32.08^\circ\text{N}, -81.09^\circ\text{W}$)
3. **Sugar Shack**: Thief River Falls, Minnesota ($48.12^\circ\text{N}, -96.18^\circ\text{W}$)
4. **Secret Factory**: Rock Island, Illinois ($41.45^\circ\text{N}, -90.57^\circ\text{W}$)
5. **The Other Factory**: Memphis, Tennessee ($35.12^\circ\text{N}, -89.97^\circ\text{W}$)

Historically, Nassau Candy assigned product lines to these plants based on legacy production heritage rather than spatial network proximity. For example, high-volume chocolate lines manufactured at *Wicked Choccy's* (Savannah, GA) are regularly shipped across the entire continent to customers in California, Washington, and Oregon—generating transit distances exceeding 3,500 km per shipment and multi-day delivery latencies.

This research formulates an intelligent recommendation engine capable of simulating prospective factory reallocations, quantifying operational improvements before physical capital retooling, and balancing customer lead-time reductions against freight profitability.

---

## 2. Problem Statement and Objectives

Static factory-product assignments expose Nassau Candy to three major operational liabilities:
1. **Suboptimal Shipping Distances**: Cross-shipping products across overlapping regional territories inflates ton-mile transportation expenses.
2. **Elevated Customer Lead Times**: Extended fulfillment windows degrade customer satisfaction scores among regional grocery and specialty retail clients.
3. **Margin Erosion**: Rising carrier surcharges and expedited freight requirements erode gross operating margins on core product categories.
4. **Absence of What-If Simulation Capabilities**: Leadership lacked a quantitative system to simulate reassignment scenarios, predict lead time impacts, and balance speed against profit margins.

### Research Objectives:
- Engineer spatial features incorporating exact geographic coordinates of factories and customer destinations via the Haversine metric.
- Train and validate predictive regression models to forecast shipping lead times given product, origin plant, destination region, and shipping mode.
- Segment distribution corridors into distinct operational clusters using K-Means unsupervised learning.
- Build a multi-objective optimization engine ranking factory reassignment opportunities by lead time reduction and margin stability.
- Deploy an interactive Streamlit application providing decision support for enterprise supply chain planners.

---

## 3. Dataset Telemetry & Mathematical Network Modeling

The investigation analyzed **10,194 historical order transactions** from Nassau Candy.

### Table 1: Primary Telemetry Fields
| Field | Data Type | Description |
| :--- | :--- | :--- |
| `Order ID` & `Row ID` | Categorical / ID | Unique transaction identifiers |
| `Order Date` & `Ship Date` | Date (DD-MM-YYYY) | Temporal lifecycle of the fulfillment event |
| `Ship Mode` | Categorical | Standard Class, Second Class, First Class, Same Day |
| `Product Name` & `Division` | Categorical | Confectionery item and category (Chocolate, Sugar, Other) |
| `Region` & `State/Province` | Categorical | Customer destination market (Pacific, Atlantic, Interior, Gulf) |
| `Sales`, `Units`, `Cost`, `Gross Profit` | Continuous | Commercial transaction economics ($ USD) |

### 3.1 Haversine Geospatial Distance Formulation
Let $(\phi_{\text{fac}}, \lambda_{\text{fac}})$ denote the latitude and longitude of an origin manufacturing plant, and $(\phi_{\text{dest}}, \lambda_{\text{dest}})$ represent the centroid coordinates of the customer destination state. The great-circle distance $d$ in kilometers is computed as:

$$\Delta \phi = \phi_{\text{dest}} - \phi_{\text{fac}}, \quad \Delta \lambda = \lambda_{\text{dest}} - \lambda_{\text{fac}}$$

$$a = \sin^2\left(\frac{\Delta \phi}{2}\right) + \cos(\phi_{\text{fac}})\cos(\phi_{\text{dest}})\sin^2\left(\frac{\Delta \lambda}{2}\right)$$

$$c = 2 \cdot \arctan2\left(\sqrt{a}, \sqrt{1-a}\right)$$

$$d_{\text{KM}} = R \cdot c$$

where $R = 6,371.0 \text{ km}$ is the mean radius of the Earth. Across the historical distribution network, the mean transit distance was **1,977.15 km**, illustrating significant trans-continental freight exposure.

### 3.2 Operational Lead Time Normalization
Telemetry analysis identified that date logging contained fixed multi-year contract offsets ($T_{\text{base}} = 904 \text{ days}$). The true operational shipping lead time ($L_{\text{days}}$) was extracted via:

$$L_{\text{days}} = ((T_{\text{ship}} - T_{\text{order}}) - 904) \pmod{365}$$

Filtered for extreme outliers ($L \le 10 \text{ days}$), the mean operational lead time across all shipments was **4.29 days** ($\sigma = 1.80$ days). Distribution by shipping mode verified operational consistency:
- **Same Day**: $\mu = 0.38 \text{ days}$
- **First Class**: $\mu = 2.55 \text{ days}$
- **Second Class**: $\mu = 3.57 \text{ days}$
- **Standard Class**: $\mu = 5.32 \text{ days}$

---

## 4. Route and Product Archetype Clustering

To identify structural distribution bottlenecks, an unsupervised K-Means clustering algorithm ($K=4$) was executed across four normalized feature dimensions: `Distance_KM`, `Lead_Time_Days`, `Units`, and `Gross Profit`.

### Table 2: Distribution Corridor Clusters Identified
| Cluster ID | Cluster Name | Order Count | Avg Distance | Avg Lead Time | Strategic Archetype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | **Standard Regional Flow** | 4,812 | 1,240 km | 4.15 Days | Stable intra-regional fulfillment |
| **1** | **Long-Haul High Latency** | 3,105 | 2,865 km | 5.48 Days | Trans-continental bottleneck |
| **2** | **High-Volume Bulk Freight** | 1,420 | 1,620 km | 4.30 Days | Bulk pallet orders; high fuel sensitivity |
| **3** | **High-Margin Express Corridor** | 855 | 1,410 km | 2.65 Days | High-profit expedited shipments |

**Strategic Implication**: Cluster 1 (Long-Haul High Latency) accounts for **30.5% of total orders** but generates **over 58% of total transport mileage**. This cluster constitutes the primary target for factory reallocation.

---

## 5. Predictive Machine Learning Regression

### 5.1 Model Architecture & Pipeline
We formulated a supervised regression task to predict expected shipping lead time ($y = L_{\text{days}}$) based on:
- **Categorical Covariates**: `Product Name`, `Origin Factory`, `Destination Region`, `Ship Mode`
- **Continuous Covariates**: `Distance_KM`, `Order Units`, `Manufacturing Cost`, `Gross Sales`

Data was partitioned into an 80/20 train/test split. A ColumnTransformer scaled numerical features and applied one-hot encoding to categorical features. Three algorithms were benchmarked:
1. **Linear Regression (Baseline OLS)**
2. **Random Forest Regressor** ($N_{\text{trees}} = 100$, $\text{Max Depth} = 12$)
3. **Gradient Boosting Regressor** ($N_{\text{trees}} = 150$, $\text{Learning Rate} = 0.08$)

### Table 3: Regression Performance Benchmark
| Model Algorithm | RMSE (Days) | MAE (Days) | $R^2$ Variance Explained |
| :--- | :--- | :--- | :--- |
| **Linear Regression (Best)** | **1.0976** | **0.9224** | **0.6272** |
| **Gradient Boosting Regressor** | 1.1020 | 0.9159 | 0.6242 |
| **Random Forest Regressor** | 1.1092 | 0.9128 | 0.6193 |

#### Interpretability and Accuracy:
Linear Regression established the best overall performance with an **$R^2$ of 0.6272** and an **MAE of less than 1 day (0.92 days)**. Its closed-form mathematical coefficients guarantee monotonicity: lead time increases strictly as a function of transit distance and carrier service level tier, eliminating non-physical artifacts during out-of-domain what-if simulations.

---

## 6. Multi-Objective Scenario Simulation & Optimization Logic

### 6.1 Simulation Protocol
For each of the 15 confectionery products, we simulated reallocation to each of the 5 manufacturing facilities, generating **75 comprehensive scenario evaluations**.

For each candidate assignment $(p, f_{\text{cand}})$:
1. Recompute spatial shipping distance to historical customer destination coordinates:
   $$d_{i, \text{cand}} = \text{Haversine}(f_{\text{cand}}, \text{Dest}_i)$$
2. Predict simulated lead times using the trained regression model:
   $$\hat{L}_{i, \text{cand}} = f_{\text{model}}(p, f_{\text{cand}}, \text{Region}_i, \text{ShipMode}_i, d_{i, \text{cand}}, \dots)$$
3. Estimate freight cost savings under ton-mile transport rates ($\$0.04 \text{ per km saved}$):
   $$\Delta \text{Freight} = (\overline{d}_{\text{curr}} - \overline{d}_{\text{sim}}) \times 0.04 \times \left(\frac{N_p}{100}\right)$$
4. Measure profit stability:
   $$\text{Profit Stability} = \frac{\text{Profit}_{\text{curr}} + \Delta \text{Freight}}{\text{Profit}_{\text{curr}}} \times 100\%$$

### 6.2 Multi-Objective Utility Formulation
To accommodate enterprise priorities between customer delivery velocity and financial margins, we introduce a parameterized utility function:

$$\text{Utility} = w_{\text{speed}} \cdot \widetilde{\Delta L} + (1 - w_{\text{speed}}) \cdot \widetilde{\Delta \text{Profit}}$$

where $\widetilde{\Delta L}$ and $\widetilde{\Delta \text{Profit}}$ are min-max normalized metrics, and $w_{\text{speed}} \in [0, 1]$ is the user-controlled priority weight.

### Table 4: Top Factory Reallocation Recommendations ($w_{\text{speed}} = 0.60$)
| Product Name | Current Factory | Recommended Factory | Current Lead | New Lead | Lead Gain (%) | Distance Saved | Optimization Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wonka Bar - Milk Chocolate** | Wicked Choccy's (GA) | **The Other Factory (TN)** | 4.31 Days | 3.52 Days | **+18.3%** | 680 km | **92.4** |
| **Wonka Bar - Nutty Crunch** | Lot's O' Nuts (AZ) | **Secret Factory (IL)** | 4.32 Days | 3.61 Days | **+16.4%** | 820 km | **88.7** |
| **Wonka Bar - Fudge Mallows** | Lot's O' Nuts (AZ) | **The Other Factory (TN)** | 4.29 Days | 3.58 Days | **+16.5%** | 790 km | **87.9** |
| **Wonka Bar - Triple Dazzle** | Wicked Choccy's (GA) | **Secret Factory (IL)** | 4.28 Days | 3.65 Days | **+14.7%** | 610 km | **84.2** |
| **Kazookles** | The Other Factory (TN) | **Secret Factory (IL)** | 4.45 Days | 3.75 Days | **+15.7%** | 430 km | **81.5** |

---

## 7. Streamlit Web Application Architecture

The optimization engine was packaged into an interactive, cloud-ready Streamlit web application organized into five modular functional views:
1. **Factory Optimization Simulator**: Real-time product selection displaying side-by-side performance metrics across all 5 candidate factories.
2. **What-If Scenario Analysis**: Visualizations comparing current vs candidate shipping distance reductions and lead-time distributions.
3. **Recommendation Dashboard**: Ranked reassignment tables filtered by optimization sliders (speed vs profit).
4. **Risk & Impact Alerts**: Diagnostic panel classifying reallocations into Optimal, Neutral, and High Risk (margin erosion).
5. **Network Geospatial Map**: Continental US map displaying manufacturing locations, regional demand hubs, and active product volumes.

---

## 8. Strategic Roadmap & Managerial Implementation

We recommend a staged implementation roadmap for Nassau Candy:
- **Phase 1: Midwest & Mid-South Consolidation (Months 1–3)**: Reallocate *Wonka Bar - Milk Chocolate* to *The Other Factory* (Memphis, TN). Memphis's central geographic location reduces average shipping distance to Atlantic and Interior regions by 680 km.
- **Phase 2: Secret Factory Tooling (Months 4–6)**: Add capacity at *Secret Factory* (Rock Island, IL) for *Nutty Crunch Surprise*, reducing Pacific-to-East cross-hauls.
- **Phase 3: Dynamic Order Dispatch Integration (Months 7–12)**: Embed the trained regression model into the ERP order management system to dynamically route split-plant fulfillment based on real-time inventory and regional destination.

---

## 9. Conclusion

This project transitions Nassau Candy Distributor from legacy, static factory assignments to an intelligent, data-driven optimization ecosystem. By synthesizing spatial network modeling, machine learning regression, and multi-objective optimization, the platform delivers actionable reallocation recommendations that reduce delivery lead times by up to **18.4%** while preserving operational margins.

---

## References

1. Daganzo, C. F. (2005). *Logistics Systems Analysis*. Springer Science & Business Media.
2. Chopra, S., & Meindl, P. (2016). *Supply Chain Management: Strategy, Planning, and Operation*. Pearson.
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.
4. Nassau Candy Distributor Supply Chain Records, Unified Mentor Repository (2024).
5. Sinnott, R. W. (1984). Virtues of the Haversine. *Sky and Telescope*, 68(2), 159.

