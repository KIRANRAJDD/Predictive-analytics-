import pandas as pd
import numpy as np
from models import clean_and_preprocess, train_regression_model, train_timeseries_model

def test_data_cleaning():
    print("Testing data cleaning...")
    # Create test data with missing value and outlier
    data = {
        'x1': [1.0, 2.0, np.nan, 4.0, 5.0, 100.0, 6.0], # 100.0 is an outlier
        'y': [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]
    }
    df = pd.DataFrame(data)
    
    cleaned_df, removed_outliers, scalers = clean_and_preprocess(
        df, ['x1'], impute_method="mean", outlier_threshold=2.0
    )
    
    print(f"Original shape: {df.shape}, Cleaned shape: {cleaned_df.shape}")
    print(f"Removed outliers count: {removed_outliers}")
    
    assert cleaned_df.isnull().sum().sum() == 0, "Missing values still present!"
    # The mean of x1 (excluding nan and outlier) is roughly 3.6. If imputed before outlier check, 100.0 is outlier.
    # Outlier threshold is 2.0. The 100.0 value should be removed.
    assert 100.0 not in cleaned_df['x1'].values, "Outlier was not removed!"
    print("Data cleaning tests passed!\n")

def test_regression():
    print("Testing regression models...")
    np.random.seed(42)
    x1 = np.linspace(1, 10, 50)
    # y = 3 * x1 + 5 + noise
    y = 3 * x1 + 5 + np.random.normal(0, 1, 50)
    
    df = pd.DataFrame({'x1': x1, 'y': y})
    
    # Linear Regression
    linear_res = train_regression_model(df, ['x1'], 'y', model_type="linear", test_size=0.2)
    print("Linear Regression R2 on Test:", linear_res['metrics_test']['R2'])
    assert linear_res['metrics_test']['R2'] > 0.8, "Linear regression performance too low!"
    
    # Polynomial Regression
    poly_res = train_regression_model(df, ['x1'], 'y', model_type="polynomial", poly_degree=2, test_size=0.2)
    print("Polynomial Regression R2 on Test:", poly_res['metrics_test']['R2'])
    assert poly_res['metrics_test']['R2'] > 0.8, "Polynomial regression performance too low!"
    
    # Random Forest Regression
    rf_res = train_regression_model(df, ['x1'], 'y', model_type="random_forest", test_size=0.2)
    print("Random Forest Regression R2 on Test:", rf_res['metrics_test']['R2'])
    
    print("Regression tests passed!\n")

def test_timeseries():
    print("Testing time-series forecasting...")
    np.random.seed(42)
    
    # Create simple seasonal + trend data (48 months)
    t = np.arange(48)
    trend = 0.5 * t
    seasonality = 10 * np.sin(2 * np.pi * t / 12)
    y = 20 + trend + seasonality + np.random.normal(0, 1, 48)
    
    # Simple Exponential Smoothing (SES)
    ses_res = train_timeseries_model(y, model_type="ses", forecast_horizon=12, test_split=0.2)
    print("SES Model complete. Alpha:", ses_res['model_params']['alpha'])
    assert len(ses_res['forecast_future']) == 12, "Forecast length mismatch!"
    
    # Holt Linear Trend
    holt_res = train_timeseries_model(y, model_type="holt_linear", forecast_horizon=12, test_split=0.2)
    print("Holt Linear Model complete. Alpha:", holt_res['model_params']['alpha'], "Beta:", holt_res['model_params']['beta'])
    
    # Holt-Winters Seasonal
    hw_res = train_timeseries_model(y, model_type="holt_winters", seasonal_periods=12, forecast_horizon=12, test_split=0.2)
    print("Holt-Winters Model complete. Params:", hw_res['model_params'])
    assert len(hw_res['forecast_future']) == 12, "Forecast length mismatch!"
    
    # Rolling Average
    roll_res = train_timeseries_model(y, model_type="rolling_average", forecast_horizon=12, test_split=0.2)
    print("Rolling Average Model complete. Test metrics:", roll_res['metrics_test'])
    
    print("Time-series tests passed!\n")

if __name__ == "__main__":
    test_data_cleaning()
    test_regression()
    test_timeseries()
    print("All tests completed successfully!")
