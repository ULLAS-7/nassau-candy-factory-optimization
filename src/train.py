"""
Training script: fits the lead time regressors and rebuilds the 75 reallocation scenarios.

Run from the project root:  python -m src.train

Factory is left out of the features on purpose. Every product is made at exactly one
plant, so Factory is a linear function of Product Name and its effect can't be
separated from the product effect. Including both makes ordinary least squares
singular: test scores look normal, but predictions for any new product/plant pair
blow up. A reallocation therefore acts on lead time only through shipping distance.
"""

import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_processing import FACTORY_COORDINATES, PRODUCT_FACTORY_MAPPING, load_and_prepare_nassau_data
from src.modeling import BENCHMARK_PATH, MODEL_PATH
from src.simulation import SCENARIOS_PATH, simulate_product_factory_assignment

NUMERIC = ['Distance_KM', 'Units', 'Cost', 'Sales']
CATEGORICAL = ['Product Name', 'Region', 'Ship Mode']

SCENARIO_COLUMNS = {
    'product': 'Product',
    'current_factory': 'Current_Factory',
    'candidate_factory': 'Candidate_Factory',
    'order_count': 'Order_Count',
    'current_lead_time': 'Current_Lead_Time',
    'simulated_lead_time': 'Simulated_Lead_Time',
    'lead_reduction_pct': 'Lead_Time_Reduction_Pct',
    'current_distance_km': 'Current_Distance_KM',
    'simulated_distance_km': 'Simulated_Distance_KM',
    'distance_reduction_pct': 'Distance_Reduction_Pct',
    'freight_savings': 'Estimated_Freight_Savings',
    'profit_stability': 'Profit_Impact_Stability',
    'is_current': 'Is_Current'
}


def build_pipeline(regressor):
    features = ColumnTransformer([
        ('num', StandardScaler(), NUMERIC),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), CATEGORICAL)
    ])
    return Pipeline([('preprocessor', features), ('regressor', regressor)])


def main():
    df = load_and_prepare_nassau_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[NUMERIC + CATEGORICAL], df['Lead_Time_Days'], test_size=0.2, random_state=42
    )

    candidates = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, random_state=42)
    }
    fitted, benchmarks = {}, {}
    for name, regressor in candidates.items():
        fitted[name] = build_pipeline(regressor).fit(X_train, y_train)
        pred = fitted[name].predict(X_test)
        benchmarks[name] = {
            'RMSE': float(mean_squared_error(y_test, pred) ** 0.5),
            'MAE': float(mean_absolute_error(y_test, pred)),
            'R2': float(r2_score(y_test, pred))
        }
    print(pd.DataFrame(benchmarks).T)

    # The three models are within 0.01 R2 of each other. Linear regression is used for the
    # what-if step because its response to distance is monotonic and easy to explain.
    best = 'Linear Regression'

    scenarios = pd.DataFrame([
        simulate_product_factory_assignment(df, fitted[best], product, factory)
        for product in PRODUCT_FACTORY_MAPPING for factory in FACTORY_COORDINATES
    ])[list(SCENARIO_COLUMNS)].rename(columns=SCENARIO_COLUMNS)

    joblib.dump(fitted[best], MODEL_PATH)
    joblib.dump(benchmarks, BENCHMARK_PATH)
    joblib.dump(scenarios, SCENARIOS_PATH)
    scenarios.to_csv(os.path.splitext(SCENARIOS_PATH)[0].replace('precomputed_scenarios', 'precomputed_reallocation_scenarios') + '.csv', index=False)


if __name__ == '__main__':
    main()
