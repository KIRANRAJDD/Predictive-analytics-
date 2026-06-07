import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import minimize

def clean_and_preprocess(df, columns_to_clean, impute_method="mean", outlier_threshold=3.0, scale_method=None):
    """
    Cleans and preprocesses the dataframe.
    - impute_method: 'mean', 'median', 'mode', 'ffill', 'bfill', 'drop'
    - outlier_threshold: float, Z-score threshold for outlier detection (None to disable)
    - scale_method: 'minmax', 'standard', None
    """
    cleaned_df = df.copy()
    
    # 1. Handle Missing Values
    for col in columns_to_clean:
        if col not in cleaned_df.columns:
            continue
            
        # Check if column is numeric
        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
            if cleaned_df[col].isnull().any():
                if impute_method == "mean":
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mean())
                elif impute_method == "median":
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
                elif impute_method == "mode":
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode().iloc[0] if not cleaned_df[col].mode().empty else 0)
                elif impute_method == "ffill":
                    cleaned_df[col] = cleaned_df[col].ffill()
                elif impute_method == "bfill":
                    cleaned_df[col] = cleaned_df[col].bfill()
                elif impute_method == "drop":
                    cleaned_df = cleaned_df.dropna(subset=[col])
        else:
            # Non-numeric imputation
            if cleaned_df[col].isnull().any():
                if impute_method in ["mean", "median"]:
                    # Fallback to mode for categoricals
                    cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode().iloc[0] if not cleaned_df[col].mode().empty else "Missing")
                elif impute_method == "ffill":
                    cleaned_df[col] = cleaned_df[col].ffill()
                elif impute_method == "bfill":
                    cleaned_df[col] = cleaned_df[col].bfill()
                elif impute_method == "drop":
                    cleaned_df = cleaned_df.dropna(subset=[col])
                    
    # 2. Outlier Detection and Removal (Z-Score method)
    outlier_indices = []
    if outlier_threshold is not None:
        for col in columns_to_clean:
            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                col_mean = cleaned_df[col].mean()
                col_std = cleaned_df[col].std()
                if col_std > 0:
                    z_scores = (cleaned_df[col] - col_mean) / col_std
                    outliers = cleaned_df[np.abs(z_scores) > outlier_threshold].index
                    outlier_indices.extend(outliers)
        
        # Remove unique outlier indices
        if outlier_indices:
            cleaned_df = cleaned_df.drop(index=list(set(outlier_indices))).reset_index(drop=True)
            
    # 3. Scaling / Normalization (returns a copy of data and scaler objects if requested)
    scalers = {}
    if scale_method in ["standard", "minmax"]:
        for col in columns_to_clean:
            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()
                # Fit and transform
                cleaned_df[col] = scaler.fit_transform(cleaned_df[[col]].values)
                scalers[col] = scaler
                
    return cleaned_df, len(outlier_indices), scalers

def calculate_metrics(y_true, y_pred):
    """Calculates forecasting evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Calculate MAPE
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = 0.0
        
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2)
    }

# --- Regression Model Wrapper ---
def train_regression_model(df, features, target, model_type="linear", poly_degree=2, test_size=0.2, random_state=42):
    """
    Trains a regression model and returns performance metrics, predictions, and feature importances.
    """
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Model Selection
    if model_type == "linear":
        model = LinearRegression()
        model.fit(X_train, y_train)
        coefs = model.coef_
        intercept = model.intercept_
        importance = dict(zip(features, [float(c) for c in coefs]))
    elif model_type == "ridge":
        model = Ridge(alpha=1.0)
        model.fit(X_train, y_train)
        coefs = model.coef_
        importance = dict(zip(features, [float(c) for c in coefs]))
    elif model_type == "polynomial":
        poly = PolynomialFeatures(degree=poly_degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)
        model = LinearRegression()
        model.fit(X_train_poly, y_train)
        # Create poly feature names
        feature_names = poly.get_feature_names_out(features)
        importance = dict(zip(feature_names, [float(c) for c in model.coef_]))
    elif model_type == "random_forest":
        model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        model.fit(X_train, y_train)
        importance = dict(zip(features, [float(imp) for imp in model.feature_importances_]))
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    # Predict
    if model_type == "polynomial":
        y_pred_train = model.predict(X_train_poly)
        y_pred_test = model.predict(X_test_poly)
        X_all_poly = poly.transform(X)
        y_pred_all = model.predict(X_all_poly)
    else:
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        y_pred_all = model.predict(X)
        
    metrics_train = calculate_metrics(y_train, y_pred_train)
    metrics_test = calculate_metrics(y_test, y_pred_test)
    
    # Prepare details for visualization
    results = {
        "metrics_train": metrics_train,
        "metrics_test": metrics_test,
        "feature_importance": importance,
        "predictions": {
            "indices": list(df.index),
            "actual": [float(val) for val in y],
            "predicted": [float(val) for val in y_pred_all]
        },
        "train_indices": list(X_train.index),
        "test_indices": list(X_test.index)
    }
    
    return results


# --- Time Series Forecasting Algorithms ---

class SimpleExponentialSmoothing:
    """Simple Exponential Smoothing (SES) for data with no trend or seasonality."""
    def __init__(self, alpha=None):
        self.alpha = alpha
        self.level = None
        
    def fit(self, y):
        y = np.array(y)
        if self.alpha is None:
            # Optimize alpha
            def sse(params):
                alpha = params[0]
                if alpha < 0 or alpha > 1:
                    return 1e10
                levels = np.zeros(len(y))
                levels[0] = y[0]
                for t in range(1, len(y)):
                    levels[t] = alpha * y[t] + (1 - alpha) * levels[t-1]
                return np.sum((y[1:] - levels[:-1])**2)
            
            res = minimize(sse, [0.5], method='L-BFGS-B', bounds=[(0.01, 0.99)])
            self.alpha = float(res.x[0])
            
        # Run final fit
        self.levels = np.zeros(len(y))
        self.levels[0] = y[0]
        for t in range(1, len(y)):
            self.levels[t] = self.alpha * y[t] + (1 - self.alpha) * self.levels[t-1]
        self.level = self.levels[-1]
        
        # Fitted values (one-step ahead predictions)
        self.fitted = np.zeros(len(y))
        self.fitted[0] = y[0]
        for t in range(1, len(y)):
            self.fitted[t] = self.levels[t-1]
        return self
        
    def forecast(self, steps):
        # SES forecasts are flat
        return np.full(steps, self.level)

class DoubleExponentialSmoothing:
    """Holt's Linear Trend method for data with a trend but no seasonality."""
    def __init__(self, alpha=None, beta=None):
        self.alpha = alpha
        self.beta = beta
        
    def fit(self, y):
        y = np.array(y)
        n = len(y)
        
        if self.alpha is None or self.beta is None:
            # Optimize parameters
            def sse(params):
                a, b = params
                if not (0 <= a <= 1 and 0 <= b <= 1):
                    return 1e10
                levels = np.zeros(n)
                trends = np.zeros(n)
                levels[0] = y[0]
                trends[0] = y[1] - y[0]
                
                for t in range(1, n):
                    levels[t] = a * y[t] + (1 - a) * (levels[t-1] + trends[t-1])
                    trends[t] = b * (levels[t] - levels[t-1]) + (1 - b) * trends[t-1]
                
                # Fitted value is level[t-1] + trend[t-1]
                fitted = levels[:-1] + trends[:-1]
                return np.sum((y[1:] - fitted)**2)
            
            initial_guess = [self.alpha if self.alpha is not None else 0.5,
                             self.beta if self.beta is not None else 0.1]
            bounds = [(0.01, 0.99), (0.01, 0.99)]
            res = minimize(sse, initial_guess, method='L-BFGS-B', bounds=bounds)
            self.alpha, self.beta = [float(x) for x in res.x]
            
        # Final fit
        self.levels = np.zeros(n)
        self.trends = np.zeros(n)
        self.levels[0] = y[0]
        self.trends[0] = y[1] - y[0] if n > 1 else 0
        
        for t in range(1, n):
            self.levels[t] = self.alpha * y[t] + (1 - self.alpha) * (self.levels[t-1] + self.trends[t-1])
            self.trends[t] = self.beta * (self.levels[t] - self.levels[t-1]) + (1 - self.beta) * self.trends[t-1]
            
        self.fitted = np.zeros(n)
        self.fitted[0] = y[0]
        for t in range(1, n):
            self.fitted[t] = self.levels[t-1] + self.trends[t-1]
            
        return self
        
    def forecast(self, steps):
        l = self.levels[-1]
        b = self.trends[-1]
        return np.array([l + (h * b) for h in range(1, steps + 1)])

class HoltWinters:
    """Holt-Winters Triple Exponential Smoothing (Additive Seasonality)."""
    def __init__(self, seasonal_periods, alpha=None, beta=None, gamma=None):
        self.sp = seasonal_periods
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
    def _initial_values(self, y):
        # Initial Level
        level = np.mean(y[:self.sp])
        
        # Initial Trend (average of differences across seasons)
        trend_sum = 0.0
        for i in range(self.sp):
            trend_sum += (y[i + self.sp] - y[i]) / self.sp
        trend = trend_sum / self.sp
        
        # Initial Seasonals (deviations from the average)
        seasonals = [y[i] - level for i in range(self.sp)]
        return level, trend, seasonals

    def fit(self, y):
        y = np.array(y)
        n = len(y)
        p = self.sp
        
        if n < 2 * p:
            raise ValueError(f"Dataset too small ({n} points) for seasonal period of {p}. Need at least {2*p} points.")

        if self.alpha is None or self.beta is None or self.gamma is None:
            # Optimize parameters
            def sse(params):
                a, b, g = params
                if not (0 <= a <= 1 and 0 <= b <= 1 and 0 <= g <= 1):
                    return 1e10
                
                l, t_val, s = self._initial_values(y)
                seasonals = list(s)
                
                fitted = np.zeros(n)
                # First seasonal period fitted is just historical
                for idx in range(p):
                    fitted[idx] = y[idx]
                    
                l_prev = l
                t_prev = t_val
                
                for idx in range(p, n):
                    val = y[idx]
                    # Forecast for this step
                    fitted[idx] = l_prev + t_prev + seasonals[idx - p]
                    
                    # Update Level, Trend, Seasonals
                    l_new = a * (val - seasonals[idx - p]) + (1 - a) * (l_prev + t_prev)
                    t_new = b * (l_new - l_prev) + (1 - b) * t_prev
                    s_new = g * (val - l_prev - t_prev) + (1 - g) * seasonals[idx - p]
                    
                    seasonals.append(s_new)
                    l_prev = l_new
                    t_prev = t_new
                    
                return np.sum((y[p:] - fitted[p:])**2)
            
            initial_guess = [
                self.alpha if self.alpha is not None else 0.2,
                self.beta if self.beta is not None else 0.1,
                self.gamma if self.gamma is not None else 0.3
            ]
            bounds = [(0.01, 0.99), (0.01, 0.99), (0.01, 0.99)]
            res = minimize(sse, initial_guess, method='L-BFGS-B', bounds=bounds)
            self.alpha, self.beta, self.gamma = [float(x) for x in res.x]

        # Final Fit
        self.levels = np.zeros(n)
        self.trends = np.zeros(n)
        self.seasonals = []
        
        l_init, t_init, s_init = self._initial_values(y)
        self.seasonals.extend(s_init)
        
        self.fitted = np.zeros(n)
        for idx in range(p):
            self.fitted[idx] = y[idx]
            
        l_prev = l_init
        t_prev = t_init
        
        self.levels[p-1] = l_prev
        self.trends[p-1] = t_prev
        
        for idx in range(p, n):
            val = y[idx]
            self.fitted[idx] = l_prev + t_prev + self.seasonals[idx - p]
            
            l_new = self.alpha * (val - self.seasonals[idx - p]) + (1 - self.alpha) * (l_prev + t_prev)
            t_new = self.beta * (l_new - l_prev) + (1 - self.beta) * t_prev
            s_new = self.gamma * (val - l_prev - t_prev) + (1 - self.gamma) * self.seasonals[idx - p]
            
            self.levels[idx] = l_new
            self.trends[idx] = t_new
            self.seasonals.append(s_new)
            
            l_prev = l_new
            t_prev = t_new
            
        return self
        
    def forecast(self, steps):
        p = self.sp
        n = len(self.levels)
        l = self.levels[-1]
        b = self.trends[-1]
        
        fc = []
        for h in range(1, steps + 1):
            # Index for seasonal components
            s_idx = len(self.seasonals) - p + ((h - 1) % p)
            val = l + h * b + self.seasonals[s_idx]
            fc.append(val)
        return np.array(fc)

# Time series wrapper function
def train_timeseries_model(y, model_type="holt_winters", seasonal_periods=12, alpha=None, beta=None, gamma=None, forecast_horizon=12, test_split=0.2):
    """
    Fits a time series model on y, evaluates accuracy on a test split,
    and returns predictions and future forecasts.
    """
    y = np.array(y)
    n = len(y)
    
    # Test-train split (chronological for time series)
    test_size = int(n * test_split)
    train_size = n - test_size
    
    y_train = y[:train_size]
    y_test = y[train_size:]
    
    # Select Model
    if model_type == "ses":
        model = SimpleExponentialSmoothing(alpha=alpha)
    elif model_type == "holt_linear":
        model = DoubleExponentialSmoothing(alpha=alpha, beta=beta)
    elif model_type == "holt_winters":
        model = HoltWinters(seasonal_periods=seasonal_periods, alpha=alpha, beta=beta, gamma=gamma)
    elif model_type == "rolling_average":
        # Baseline model: 3-step moving average
        fitted_train = np.zeros(len(y_train))
        for t in range(len(y_train)):
            if t == 0:
                fitted_train[t] = y_train[0]
            elif t == 1:
                fitted_train[t] = y_train[:2].mean()
            else:
                start_idx = max(0, t - 3)
                fitted_train[t] = y_train[start_idx:t].mean()
                
        # Simple rolling average forecast
        last_values = list(y_train[-3:])
        fc_test = []
        for _ in range(len(y_test)):
            next_val = np.mean(last_values)
            fc_test.append(next_val)
            last_values.pop(0)
            last_values.append(next_val)
            
        last_values_all = list(y[-3:])
        fc_future = []
        for _ in range(forecast_horizon):
            next_val = np.mean(last_values_all)
            fc_future.append(next_val)
            last_values_all.pop(0)
            last_values_all.append(next_val)
            
        metrics_test = calculate_metrics(y_test, fc_test)
        
        return {
            "model_params": {"window": 3},
            "metrics_test": metrics_test,
            "fitted_train": [float(x) for x in fitted_train],
            "predictions_test": [float(x) for x in fc_test],
            "forecast_future": [float(x) for x in fc_future],
            "split_index": int(train_size)
        }
    else:
        raise ValueError(f"Unknown timeseries model type: {model_type}")
        
    # Fit model on training data
    model.fit(y_train)
    
    # Predict on test split
    predictions_test = model.forecast(len(y_test))
    metrics_test = calculate_metrics(y_test, predictions_test)
    
    # Re-fit model on FULL data to forecast future
    full_model = None
    if model_type == "ses":
        full_model = SimpleExponentialSmoothing(alpha=model.alpha)
    elif model_type == "holt_linear":
        full_model = DoubleExponentialSmoothing(alpha=model.alpha, beta=model.beta)
    elif model_type == "holt_winters":
        full_model = HoltWinters(seasonal_periods=seasonal_periods, alpha=model.alpha, beta=model.beta, gamma=model.gamma)
        
    full_model.fit(y)
    forecast_future = full_model.forecast(forecast_horizon)
    
    params = {"alpha": float(model.alpha)}
    if hasattr(model, "beta") and model.beta is not None:
        params["beta"] = float(model.beta)
    if hasattr(model, "gamma") and model.gamma is not None:
        params["gamma"] = float(model.gamma)
        
    return {
        "model_params": params,
        "metrics_test": metrics_test,
        "fitted_train": [float(x) for x in model.fitted],
        "predictions_test": [float(x) for x in predictions_test],
        "forecast_future": [float(x) for x in forecast_future],
        "split_index": int(train_size)
    }
