import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_web_traffic():
    # 365 days of website visits
    np.random.seed(42)
    start_date = datetime(2025, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(365)]
    
    # Trend: slow linear growth
    trend = np.linspace(500, 1500, 365)
    
    # Weekly seasonality: weekdays are busy, weekends are slow
    # weekdays = 0 to 6 (Mon to Sun)
    seasonality = []
    for d in dates:
        weekday = d.weekday()
        if weekday < 5:  # Mon-Fri
            s = np.random.uniform(200, 400)
        else:  # Sat-Sun
            s = np.random.uniform(-300, -100)
        seasonality.append(s)
    
    # Noise
    noise = np.random.normal(0, 50, 365)
    
    # Clean visits
    visits = trend + seasonality + noise
    visits = np.clip(visits, 50, None).astype(int)
    
    # Introduce a few missing values and outliers for cleaning demonstration
    visits_with_anomalies = visits.astype(float)
    # 3 missing values
    visits_with_anomalies[45] = np.nan
    visits_with_anomalies[120] = np.nan
    visits_with_anomalies[280] = np.nan
    
    # 2 high outliers
    visits_with_anomalies[180] = visits[180] * 3.0
    visits_with_anomalies[310] = visits[310] * 2.5
    
    df = pd.DataFrame({
        'Date': [d.strftime('%Y-%m-%d') for d in dates],
        'Visits': visits_with_anomalies
    })
    
    os.makedirs('sample_data', exist_ok=True)
    df.to_csv('sample_data/web_traffic.csv', index=False)
    print("Generated web_traffic.csv")

def generate_retail_sales():
    # 6 years of monthly sales data (72 months)
    np.random.seed(100)
    start_date = datetime(2020, 1, 1)
    dates = [start_date + timedelta(days=30.4 * i) for i in range(72)]
    
    # Trend: steady upward trend
    trend = np.linspace(10000, 35000, 72)
    
    # Annual seasonality: peaks in Dec (index 11, 23, 35, etc.) and smaller peak in July (index 6, 18, 30, etc.)
    seasonality = []
    for i, d in enumerate(dates):
        month = d.month
        if month == 12:
            s = 15000  # Holiday spike
        elif month == 11:
            s = 5000   # Pre-holiday rise
        elif month == 7:
            s = 3000   # Summer bump
        elif month in [1, 2]:
            s = -4000  # Winter dip
        else:
            s = 0
        seasonality.append(s)
        
    noise = np.random.normal(0, 1000, 72)
    
    sales = trend + seasonality + noise
    sales = np.clip(sales, 1000, None).astype(int)
    
    df = pd.DataFrame({
        'Month': [d.strftime('%Y-%m') for d in dates],
        'Sales': sales
    })
    df.to_csv('sample_data/retail_sales.csv', index=False)
    print("Generated retail_sales.csv")

def generate_housing_data():
    # Feature-based regression dataset
    np.random.seed(200)
    n_samples = 150
    
    sqft = np.random.randint(800, 4500, n_samples)
    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])
    bathrooms = np.round(bedrooms * np.random.uniform(0.6, 1.2, n_samples) * 2) / 2
    bathrooms = np.clip(bathrooms, 1.0, 4.5)
    
    age = np.random.randint(0, 80, n_samples)
    distance_to_center = np.random.uniform(0.5, 25.0, n_samples)
    
    # Price model: price = 150 * sqft + 25000 * bedrooms + 15000 * bathrooms - 800 * age - 4000 * distance + noise
    noise = np.random.normal(0, 25000, n_samples)
    price = 150 * sqft + 25000 * bedrooms + 15000 * bathrooms - 800 * age - 4000 * distance_to_center + 100000 + noise
    price = np.clip(price, 50000, None).astype(int)
    
    # Introduce 3 missing values in sqft and 2 missing values in age
    sqft_with_missing = sqft.astype(float)
    sqft_with_missing[15] = np.nan
    sqft_with_missing[85] = np.nan
    sqft_with_missing[130] = np.nan
    
    age_with_missing = age.astype(float)
    age_with_missing[40] = np.nan
    age_with_missing[110] = np.nan
    
    df = pd.DataFrame({
        'SquareFeet': sqft_with_missing,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Age': age_with_missing,
        'DistanceToCenter': np.round(distance_to_center, 1),
        'Price': price
    })
    
    df.to_csv('sample_data/housing_data.csv', index=False)
    print("Generated housing_data.csv")

if __name__ == "__main__":
    generate_web_traffic()
    generate_retail_sales()
    generate_housing_data()
