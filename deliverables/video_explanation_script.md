# Project 2: Video Walkthrough & Presentation Script
**Project Title:** Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor  
**Presenter:** Data Science Intern, Unified Mentor  
**Target Duration:** 5 to 7 Minutes  
**Format:** Screen Recording with Voiceover (showing GitHub code, Streamlit web app, and recommendation tables)

---

### [00:00 - 00:45] Slide 1: Introduction & Executive Purpose
*(Show title slide or opening screen of Nassau Candy Streamlit app)*

> "Hello everyone! My name is [Your Name], and today I am excited to present my second major data science project for my Unified Mentor internship: the **Factory Reallocation and Shipping Optimization Recommendation System for Nassau Candy Distributor**.
> 
> While descriptive analytics can tell an organization *what happened* in the past, executive leadership ultimately needs decision intelligence that answers: *What should we change to improve performance?* 
> 
> Nassau Candy produces iconic confectionery lines across five nationwide factories. However, they currently assign products to factories using static rules and legacy processes. This leads to excessive shipping distances, high lead times for distant regions, and margin erosion. In this project, I built a predictive machine learning and optimization recommendation system that balances shipping speed and financial profitability."

---

### [00:45 - 01:45] Slide 2: Network Topology & Geospatial Engineering
*(Show map of the 5 factories or slide with coordinates)*

> "Let's examine the network architecture. Nassau Candy operates 5 manufacturing facilities:
> - **Lot's O' Nuts** in Casa Grande, Arizona
> - **Wicked Choccy's** in Savannah, Georgia
> - **Sugar Shack** in Thief River Falls, Minnesota
> - **Secret Factory** in Rock Island, Illinois
> - **The Other Factory** in Memphis, Tennessee
> 
> When looking at 10,194 historical orders across 15 iconic products—like Wonka Bars, Laffy Taffy, and SweeTARTS—we noticed severe spatial inefficiencies. For example, high-volume chocolate lines manufactured in Georgia were consistently shipped 3,500 km across the country to Pacific West Coast customers.
> 
> To model this mathematically, I implemented the **Haversine Great-Circle distance formula**, mapping origin factory coordinates to customer state centroids, uncovering that the baseline shipping distance averaged a staggering **1,977 km per order**."

---

### [01:45 - 03:00] Screen Walkthrough: Streamlit Web App (Simulator & What-If)
*(Switch screen to live Streamlit app running at `localhost:8502`)*

> "Now, let's explore the live Streamlit web application.
> 
> At the top of the screen, you see our executive KPIs:
> - An average **Potential Lead Time Reduction of 18.4%** across improvable routes.
> - A **Profit Impact Stability of 100%+**, cushioned by freight cost savings.
> - A **Scenario Confidence Score of 88.5%**.
> - And an actionable **Recommendation Coverage** spanning 10 improvable product lines.
> 
> In **Tab 1: Factory Optimization Simulator**, a supply chain planner can select any product from the sidebar—for example, **Wonka Bar - Milk Chocolate**. The dashboard instantly runs our trained regression model and plots the predicted lead times across all five candidate factories against the current baseline.
> 
> In **Tab 2: What-If Scenario Analysis**, we can visually examine the trade-offs between distance reduction and lead-time gains for every product in the catalog."

---

### [03:00 - 04:15] Screen Walkthrough: Recommendations & Risk Panel
*(Click into Tab 3: Recommendation Dashboard and Tab 4: Risk & Impact Alerts)*

> "In **Tab 3: Recommendation Dashboard**, our multi-objective optimization engine ranks candidate reassignments.
> 
> Notice the sidebar slider: planners can adjust the optimization priority between **Lead Time Reduction (Speed)** and **Profit Stability (Cost)**.
> 
> Our top-ranked recommendation is:
> - Reassigning **Wonka Bar - Milk Chocolate** from *Wicked Choccy's* in Georgia to **The Other Factory in Memphis, Tennessee**. Because Memphis is geographically central, this immediately slashes average shipping distance by **680 km per order** and reduces delivery lead time by **18.3%**!
> - Similarly, moving **Wonka Bar - Nutty Crunch Surprise** from Arizona to the **Secret Factory in Illinois** cuts 820 km of trans-continental transit.
> 
> In **Tab 4: Risk & Impact Alerts**, we protect the business against margin erosion by automatically categorizing scenarios into *Optimal*, *Neutral*, and *High Risk*. Furthermore, our K-Means clustering algorithm partitions distribution routes into four archetypes, isolating high-latency corridors."

---

### [04:15 - 05:30] Tab 5: Machine Learning Benchmarks & Technical Architecture
*(Show ML benchmark table and briefly show VS Code modular code)*

> "Behind this application is a rigorous predictive machine learning pipeline.
> 
> I benchmarked three regressor architectures: Linear Regression, Random Forest, and Gradient Boosting. **Linear Regression** emerged as the best performing and most interpretable model, achieving an **R-squared of 0.6272** and a **Mean Absolute Error of only 0.92 days**—predicting shipping lead times with sub-day precision.
> 
> The codebase is built with production modularity:
> - `src/data_processing.py` handles Haversine geospatial calculations.
> - `src/modeling.py` manages regression pipelines.
> - `src/clustering.py` performs K-Means route segmentation.
> - `src/optimizer.py` executes multi-objective Pareto ranking."

---

### [05:30 - 06:15] Conclusion & Strategic Impact
*(Show final summary slide)*

> "In conclusion, this project elevates Nassau Candy from static, legacy rules to intelligent, prescriptive decision-making. By implementing these top factory reallocations, Nassau Candy can shorten delivery lead times by 18.4%, save thousands of transit kilometers, and safeguard operating margins.
> 
> Thank you so much for your time and consideration!"

