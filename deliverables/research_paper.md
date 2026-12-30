# Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor

**Author:** Data Science Intern, Unified Mentor  
**Affiliation:** Unified Mentor Internship Program in Collaboration with Nassau Candy Distributor  
**Date:** November 2026  
**Keywords:** Supply Chain Optimization, Factory Reallocation, Lead Time Prediction, Supervised Machine Learning, Route Clustering, Haversine Geospatial Modeling, Multi-Objective Decision Intelligence

---

## Abstract

Confectionery distribution networks often rely on fixed factory-product assignments that are never revisited as demand moves. This paper presents a decision support system for **Nassau Candy Distributor**, built on **10,194 historical shipment records** and 5 manufacturing facilities. It combines Great-Circle Haversine distances with supervised regressors (Linear Regression, Random Forest, and Gradient Boosting) and simulates every product at every plant. The selected linear model predicts shipping lead time with **$R^2 = 0.6274$**, **$\text{MAE} = 0.9225$ days** and **$\text{RMSE} = 1.0973$ days** on held-out data. K-Means clustering separates shipments into four route archetypes; the long-haul group holds 30.1% of order lines but 48.0% of the distance. Across 75 scenarios, the best move per product cuts order-weighted shipping distance by **25.2%**, but changes predicted lead time by only **0.13%**, because lead time in this dataset depends on ship mode rather than distance. Reallocation is therefore a freight decision here, not a speed decision. The system is available as an interactive Streamlit application.

---

## 1. Introduction and Industrial Context

Confectionery manufacturing and distribution represent a high-velocity, margin-sensitive sector characterized by perishable inventory, seasonality, and regional demand dispersion. **Nassau Candy Distributor** is one of the largest specialty confectionery manufacturers and wholesale distributors in North America, producing iconic lines such as the *Wonka Bar* confectionery series, *Laffy Taffy*, *SweeTARTS*, *Nerds*, and *Kazookles*.

Currently, Nassau Candy operates five primary manufacturing and processing facilities across the continental United States:
1. **Lot's O' Nuts**: Casa Grande, Arizona ($32.88^\circ\text{N}, -111.77^\circ\text{W}$)
2. **Wicked Choccy's**: Savannah, Georgia ($32.08^\circ\text{N}, -81.09^\circ\text{W}$)
3. **Sugar Shack**: Thief River Falls, Minnesota ($48.12^\circ\text{N}, -96.18^\circ\text{W}$)
4. **Secret Factory**: Rock Island, Illinois ($41.45^\circ\text{N}, -90.57^\circ\text{W}$)
5. **The Other Factory**: Memphis, Tennessee ($35.12^\circ\text{N}, -89.97^\circ\text{W}$)

Historically, Nassau Candy assigned product lines to these plants based on legacy production heritage rather than spatial network proximity. For example, high-volume chocolate lines manufactured at *Wicked Choccy's* (Savannah, GA) are regularly shipped across the entire continent to customers in California, Washington, and Oregon—generating transit distances exceeding 3,000 km per shipment.

This research formulates an intelligent recommendation engine capable of simulating prospective factory reallocations, quantifying operational improvements before physical capital retooling, and balancing customer lead-time reductions against freight profitability.

---

## 2. Problem Statement and Objectives

Static factory-product assignments expose Nassau Candy to four operational liabilities:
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

The investigation used **10,194 historical order lines** from Nassau Candy, of which 10,192 remain after the lead time filter in Section 3.2.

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

where $R = 6,371.0 \text{ km}$ is the mean radius of the Earth. Across the historical distribution network, the mean transit distance was **1,977.15 km**, so the typical shipment crosses a large part of the country.

### 3.2 Operational Lead Time Normalization
Telemetry analysis showed that the gap between order date and ship date carries a constant multi-year offset. We treat the offset as a logging artifact, assume a base of $T_{\text{base}} = 904 \text{ days}$, and extract the operational lead time ($L_{\text{days}}$) via:

$$L_{\text{days}} = ((T_{\text{ship}} - T_{\text{order}}) - 904) \pmod{365}$$

Filtered for extreme outliers ($L \le 10 \text{ days}$), the mean operational lead time across all shipments was **4.29 days** ($\sigma = 1.79$ days). The averages by shipping mode fall in the expected order, which supports the normalization:
- **Same Day**: $\mu = 0.38 \text{ days}$
- **First Class**: $\mu = 2.55 \text{ days}$
- **Second Class**: $\mu = 3.57 \text{ days}$
- **Standard Class**: $\mu = 5.31 \text{ days}$

---

## 4. Route and Product Archetype Clustering

To identify structural distribution bottlenecks, an unsupervised K-Means clustering algorithm ($K=4$) was executed across four normalized feature dimensions: `Distance_KM`, `Lead_Time_Days`, `Units`, and `Gross Profit`.

### Table 2: Distribution Corridor Clusters Identified
| Cluster ID | Cluster Name | Order Lines | Avg Distance | Avg Lead Time | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | **Long-Haul Cross-Country** | 3,069 | 3,152 km | 4.74 Days | Longest routes |
| **1** | **High-Volume Bulk Orders** | 1,755 | 2,008 km | 4.43 Days | About 7.6 units per line; highest gross profit |
| **2** | **Regional Standard Freight** | 3,410 | 1,128 km | 5.25 Days | Shortest routes; 84% Standard Class |
| **3** | **Expedited Corridor** | 1,958 | 1,587 km | 1.78 Days | Same Day, First and Second Class |

**Implication**: Cluster 0 accounts for **30.1% of order lines** but **48.0% of total distance**, which makes it the main target for reallocation. Cluster 2 has the shortest routes and the longest lead times, an early sign that distance does not drive lead time in this data.

---

## 5. Predictive Machine Learning Regression

### 5.1 Model Architecture & Pipeline
We formulated a supervised regression task to predict expected shipping lead time ($y = L_{\text{days}}$) based on:
- **Categorical Covariates**: `Product Name`, `Destination Region`, `Ship Mode`
- **Continuous Covariates**: `Distance_KM`, `Order Units`, `Manufacturing Cost`, `Gross Sales`

`Origin Factory` is excluded. Each product is made at exactly one plant, so factory is a linear function of product and its effect cannot be identified separately. Including both makes the least squares problem singular: held-out scores look normal, but predictions for new product-plant pairs diverge. Reallocation therefore affects predicted lead time only through distance.

Data was partitioned into an 80/20 train/test split. A ColumnTransformer scaled numerical features and applied one-hot encoding to categorical features. Three algorithms were benchmarked:
1. **Linear Regression (Baseline OLS)**
2. **Random Forest Regressor** ($N_{\text{trees}} = 100$, $\text{Max Depth} = 12$)
3. **Gradient Boosting Regressor** ($N_{\text{trees}} = 150$, $\text{Learning Rate} = 0.08$)

### Table 3: Regression Performance Benchmark
| Model Algorithm | RMSE (Days) | MAE (Days) | $R^2$ Variance Explained |
| :--- | :--- | :--- | :--- |
| **Linear Regression (Selected)** | 1.0973 | 0.9225 | 0.6274 |
| **Gradient Boosting Regressor** | **1.0971** | 0.9181 | **0.6276** |
| **Random Forest Regressor** | 1.1093 | **0.9128** | 0.6192 |

#### Model Choice and Interpretation:
The three models are effectively tied: $R^2$ differs by less than 0.01. We use Linear Regression for simulation because its response to distance is monotonic and easy to explain. Its distance coefficient is only 0.012 days per standard deviation of distance, and the raw correlation between distance and lead time is 0.004. Ship mode carries nearly all of the explained variance.

---

## 6. Multi-Objective Scenario Simulation & Optimization Logic

### 6.1 Simulation Protocol
For each of the 15 confectionery products, we simulated reallocation to each of the 5 manufacturing facilities, generating **75 comprehensive scenario evaluations**.

For each candidate assignment $(p, f_{\text{cand}})$:
1. Recompute spatial shipping distance to historical customer destination coordinates:
   $$d_{i, \text{cand}} = \text{Haversine}(f_{\text{cand}}, \text{Dest}_i)$$
2. Predict lead times for the current and candidate plants with the same model, and compare the two predictions:
   $$\hat{L}_{i, \text{cand}} = f_{\text{model}}(p, \text{Region}_i, \text{ShipMode}_i, d_{i, \text{cand}}, \dots)$$
3. Estimate freight cost savings under an assumed rate of USD 0.04 per km saved, per 100 orders:
   $$\Delta \text{Freight} = (\overline{d}_{\text{curr}} - \overline{d}_{\text{sim}}) \times 0.04 \times \left(\frac{N_p}{100}\right)$$
4. Measure profit stability:
   $$\text{Profit Stability} = \frac{\text{Profit}_{\text{curr}} + \Delta \text{Freight}}{\text{Profit}_{\text{curr}}} \times 100\%$$

### 6.2 Multi-Objective Utility Formulation
To accommodate enterprise priorities between customer delivery velocity and financial margins, we introduce a parameterized utility function:

$$\text{Utility} = w_{\text{speed}} \cdot \widetilde{\Delta L} + (1 - w_{\text{speed}}) \cdot \widetilde{\Delta \text{Profit}}$$

where $\widetilde{\Delta L}$ and $\widetilde{\Delta \text{Profit}}$ are min-max normalized metrics, and $w_{\text{speed}} \in [0, 1]$ is the user-controlled priority weight.

### Table 4: Top Factory Reallocation Recommendations ($w_{\text{speed}} = 0.60$)
| Product Name | Current Factory | Recommended Factory | Current Lead | New Lead | Lead Gain | Distance Saved | Distance Cut | Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Wonka Bar - Scrumdiddlyumptious** | Lot's O' Nuts (AZ) | **Secret Factory (IL)** | 4.26 Days | 4.25 Days | 0.15% | 579 km | **27.8%** | **92.1** |
| **Wonka Bar - Fudge Mallows** | Lot's O' Nuts (AZ) | **Secret Factory (IL)** | 4.31 Days | 4.30 Days | 0.16% | 625 km | **29.6%** | **91.9** |
| **Wonka Bar - Nutty Crunch Surprise** | Lot's O' Nuts (AZ) | **Secret Factory (IL)** | 4.26 Days | 4.25 Days | 0.15% | 604 km | **29.1%** | **90.5** |
| **Wonka Bar - Triple Dazzle Caramel** | Wicked Choccy's (GA) | **Secret Factory (IL)** | 4.33 Days | 4.33 Days | 0.10% | 387 km | **20.5%** | **77.3** |
| **Wonka Bar - Milk Chocolate** | Wicked Choccy's (GA) | **Secret Factory (IL)** | 4.38 Days | 4.38 Days | 0.09% | 362 km | **19.7%** | **76.4** |

These five lines carry 9,842 order lines (96.6%). Moving them cuts their average distance from 1,994 km to 1,488 km. Of the 60 non-current scenarios, 36 are gains, 22 are high risk and 2 are marginal. Estimated freight savings for the best move per product total about USD 2,000 across the dataset.

---

## 7. Streamlit Web Application Architecture

The optimization engine was packaged into an interactive, cloud-ready Streamlit web application organized into five modular functional views:
1. **Factory Optimization Simulator**: Real-time product selection displaying side-by-side performance metrics across all 5 candidate factories.
2. **What-If Scenario Analysis**: Charts of distance reduction by candidate plant and of distance against lead time across all scenarios.
3. **Recommendation Dashboard**: Ranked reassignment tables filtered by optimization sliders (speed vs profit).
4. **Risk & Impact Alerts**: Diagnostic panel classifying reallocations into Optimal, Neutral, and High Risk (more than 5% added distance, or over $500 in added freight).
5. **Network Geospatial Map**: US map of the five plants and the products each one makes.

---

## 8. Strategic Roadmap & Managerial Implementation

- **Check capacity first**: All five high-volume lines point to *Secret Factory* (Rock Island, IL). The dataset has no plant capacity, retooling cost or production cost by plant, so these must be confirmed before any move.
- **Trial one line**: Move part of *Wonka Bar - Scrumdiddlyumptious*, which has the largest estimated freight saving, and compare real carrier invoices with the assumed rate.
- **Treat speed separately**: Shorter lead times would have to come from the ship mode mix, not from plant assignment.

### 8.1 Limitations
- Destinations are state centroids, so distances are approximate.
- The freight rate is an assumption and is not fitted to carrier data.
- The 904-day offset is inferred from the data and has not been confirmed by the data owner.
- Several sugar products have ten or fewer orders, so their large percentage gains carry little weight.

---

## 9. Conclusion

Simulating every product at every plant shows that Nassau Candy's highest-volume lines are made far from their customers. Moving the five Wonka Bar lines to a central plant would cut their shipping distance by about a quarter. The same analysis shows no meaningful lead time benefit, so the case for reallocation rests on freight cost and on capacity data that still needs to be collected.

---

## References

1. Daganzo, C. F. (2005). *Logistics Systems Analysis*. Springer Science & Business Media.
2. Chopra, S., & Meindl, P. (2016). *Supply Chain Management: Strategy, Planning, and Operation*. Pearson.
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.
4. Nassau Candy Distributor Supply Chain Records, Unified Mentor Repository (2024).
5. Sinnott, R. W. (1984). Virtues of the Haversine. *Sky and Telescope*, 68(2), 159.

