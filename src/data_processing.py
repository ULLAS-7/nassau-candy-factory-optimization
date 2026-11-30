"""
Data Processing and Feature Engineering Module for Project 2:
Factory Reallocation & Shipping Optimization Recommendation System for Nassau Candy Distributor.
"""

import os
import pandas as pd
import numpy as np

FACTORY_COORDINATES = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107)
}

PRODUCT_FACTORY_MAPPING = {
    'Wonka Bar - Nutty Crunch Surprise': "Lot's O' Nuts",
    'Wonka Bar - Fudge Mallows': "Lot's O' Nuts",
    'Wonka Bar -Scrumdiddlyumptious': "Lot's O' Nuts",
    'Wonka Bar - Milk Chocolate': "Wicked Choccy's",
    'Wonka Bar - Triple Dazzle Caramel': "Wicked Choccy's",
    'Laffy Taffy': "Sugar Shack",
    'SweeTARTS': "Sugar Shack",
    'Nerds': "Sugar Shack",
    'Fun Dip': "Sugar Shack",
    'Fizzy Lifting Drinks': "Sugar Shack",
    'Everlasting Gobstopper': "Secret Factory",
    'Hair Toffee': "The Other Factory",
    'Lickable Wallpaper': "Secret Factory",
    'Wonka Gum': "Secret Factory",
    'Kazookles': "The Other Factory"
}

STATE_COORDINATES = {
    'California': (36.7783, -119.4179),
    'New York': (40.7128, -74.0060),
    'Texas': (31.9686, -99.9018),
    'Pennsylvania': (41.2033, -77.1945),
    'Washington': (47.7511, -120.7401),
    'Illinois': (40.6331, -89.3985),
    'Ohio': (40.4173, -82.9071),
    'Florida': (27.6648, -81.5158),
    'Michigan': (44.3148, -85.6024),
    'North Carolina': (35.7596, -79.0193),
    'Virginia': (37.4316, -78.6569),
    'Arizona': (34.0489, -111.0937),
    'Tennessee': (35.5175, -86.5804),
    'Georgia': (32.1656, -82.9001),
    'Colorado': (39.5501, -105.7821),
    'Indiana': (40.2672, -86.1349),
    'Massachusetts': (42.4072, -71.3824),
    'Oregon': (43.8041, -120.5542),
    'Minnesota': (46.7296, -94.6859),
    'Wisconsin': (43.7844, -88.7879),
    'Maryland': (39.0458, -76.6413),
    'Missouri': (37.9643, -91.8318),
    'Kentucky': (37.8393, -84.2700),
    'New Jersey': (40.0583, -74.4057),
    'Delaware': (38.9108, -75.5277),
    'Connecticut': (41.6032, -73.0877),
    'Utah': (39.3210, -111.0937),
    'Arkansas': (35.2010, -91.8318),
    'Nevada': (38.8026, -116.4194),
    'Mississippi': (32.3547, -89.3985),
    'South Carolina': (33.8361, -81.1637),
    'Oklahoma': (35.0078, -97.0929),
    'Alabama': (32.3182, -86.9023),
    'New Mexico': (34.5199, -105.8701),
    'Iowa': (41.8780, -93.0977),
    'Rhode Island': (41.5801, -71.4774),
    'Kansas': (39.0119, -98.4842),
    'Louisiana': (30.9843, -91.9623),
    'Nebraska': (41.4925, -99.9018),
    'New Hampshire': (43.1939, -71.5724),
    'Idaho': (44.0682, -114.7420),
    'Montana': (46.8797, -110.3626),
    'West Virginia': (38.5976, -80.4549),
    'South Dakota': (43.9695, -99.9018),
    'North Dakota': (47.5515, -101.0020),
    'Vermont': (44.5588, -72.5778),
    'Maine': (45.2538, -69.4455),
    'District of Columbia': (38.9072, -77.0369),
    'Wyoming': (43.0760, -107.2903)
}

REGION_COORDINATES = {
    'Pacific': (37.7749, -122.4194),
    'Atlantic': (40.7128, -74.0060),
    'Interior': (41.8781, -87.6298),
    'Gulf': (29.7604, -95.3698)
}

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Computes Great Circle Haversine distance in kilometers.
    """
    R = 6371.0 # Earth radius in km
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2.0) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * (np.sin(dlon / 2.0) ** 2))
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return R * c

def load_and_prepare_nassau_data(filepath=None):
    """
    Loads raw Nassau Candy dataset, maps factory coordinates, calculates
    operational lead times, and computes shipping distances.
    """
    if filepath is None:
        potential_paths = [
            os.path.join(os.path.dirname(__file__), '..', 'data', 'project2_dataset.csv'),
            os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'project2_dataset.csv'),
            os.path.join('data', 'project2_dataset.csv'),
            'project2_dataset.csv'
        ]
        for p in potential_paths:
            if os.path.exists(p):
                filepath = p
                break

    if filepath is None or not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not locate project2_dataset.csv at {filepath}")

    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='ISO-8859-1')

    # Map Origin Factory
    df['Factory'] = df['Product Name'].map(PRODUCT_FACTORY_MAPPING)

    # Operational Lead Time Calculation
    d_ord = pd.to_datetime(df['Order Date'], format='%d-%m-%Y')
    d_shp = pd.to_datetime(df['Ship Date'], format='%d-%m-%Y')
    raw_diff = (d_shp - d_ord).dt.days
    df['Lead_Time_Days'] = (raw_diff - 904) % 365

    # Filter extreme outliers
    df_clean = df[df['Lead_Time_Days'] <= 10].copy()

    # Destination Coordinates
    dest_lats = []
    dest_lons = []
    for _, row in df_clean.iterrows():
        state = row['State/Province']
        region = row['Region']
        if state in STATE_COORDINATES:
            coords = STATE_COORDINATES[state]
        else:
            coords = REGION_COORDINATES.get(region, (39.8283, -98.5795))
        dest_lats.append(coords[0])
        dest_lons.append(coords[1])

    df_clean['Dest_Lat'] = dest_lats
    df_clean['Dest_Lon'] = dest_lons

    # Origin Factory Coordinates
    factory_lats = [FACTORY_COORDINATES[f][0] for f in df_clean['Factory']]
    factory_lons = [FACTORY_COORDINATES[f][1] for f in df_clean['Factory']]
    df_clean['Factory_Lat'] = factory_lats
    df_clean['Factory_Lon'] = factory_lons

    # Haversine Distance (KM)
    df_clean['Distance_KM'] = haversine_distance(
        df_clean['Factory_Lat'], df_clean['Factory_Lon'],
        df_clean['Dest_Lat'], df_clean['Dest_Lon']
    )

    return df_clean

