import io
import os
import pandas as pd
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

import models

app = FastAPI(
    title="ApexForecast - Predictive Analytics Studio",
    description="Backend API for loading, cleaning, and modeling historical data for trend forecasting."
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request/response structures
class CleanRequest(BaseModel):
    data: List[Dict[str, Any]]
    columns: List[str]
    impute_method: str = "mean"
    outlier_threshold: Optional[float] = 3.0
    scale_method: Optional[str] = None

class RegressionRequest(BaseModel):
    data: List[Dict[str, Any]]
    features: List[str]
    target: str
    model_type: str = "linear"
    poly_degree: int = 2
    test_size: float = 0.2
    random_state: int = 42

class ForecastRequest(BaseModel):
    data: List[Dict[str, Any]]
    time_column: str
    value_column: str
    model_type: str = "holt_winters"
    seasonal_periods: int = 12
    forecast_horizon: int = 12
    test_split: float = 0.2
    alpha: Optional[float] = None
    beta: Optional[float] = None
    gamma: Optional[float] = None

# Sample datasets catalog
SAMPLE_DATASETS = {
    "web_traffic": {
        "name": "Daily Web Traffic Visits",
        "description": "365 days of website traffic containing weekly seasonality, an upward trend, missing values, and outliers.",
        "file": "sample_data/web_traffic.csv",
        "type": "time_series",
        "time_col": "Date",
        "value_col": "Visits"
    },
    "retail_sales": {
        "name": "Monthly Retail Sales",
        "description": "6 years of monthly retail sales data showing a strong annual seasonality and steady upward trend.",
        "file": "sample_data/retail_sales.csv",
        "type": "time_series",
        "time_col": "Month",
        "value_col": "Sales"
    },
    "housing_prices": {
        "name": "Housing Prices & Specs",
        "description": "150 property records with specs (square footage, bedrooms, age, distance) to predict home sale price.",
        "file": "sample_data/housing_data.csv",
        "type": "regression",
        "target_col": "Price",
        "feature_cols": ["SquareFeet", "Bedrooms", "Bathrooms", "Age", "DistanceToCenter"]
    }
}

@app.get("/api/sample-datasets")
def get_sample_datasets():
    """Returns a dictionary of available preloaded sample datasets."""
    return SAMPLE_DATASETS

@app.get("/api/load-sample/{dataset_key}")
def load_sample_dataset(dataset_key: str):
    """Loads a preloaded CSV sample dataset and returns it as JSON."""
    if dataset_key not in SAMPLE_DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
        
    info = SAMPLE_DATASETS[dataset_key]
    file_path = info["file"]
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"File {file_path} not found. Please run generator.")
        
    df = pd.read_csv(file_path)
    
    # Calculate column summaries
    summary = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            summary[col] = {
                "type": "numeric",
                "mean": float(df[col].mean()) if not df[col].isnull().all() else None,
                "min": float(df[col].min()) if not df[col].isnull().all() else None,
                "max": float(df[col].max()) if not df[col].isnull().all() else None,
                "missing_count": int(df[col].isnull().sum())
            }
        else:
            summary[col] = {
                "type": "categorical/date",
                "unique_count": int(df[col].nunique()),
                "missing_count": int(df[col].isnull().sum())
            }
            
    return {
        "metadata": info,
        "columns": list(df.columns),
        "shape": df.shape,
        "summary": summary,
        # Replace NaN with None so it translates to JSON null
        "data": df.replace({pd.NA: None, float('nan'): None}).to_dict(orient="records")
    }

@app.post("/api/upload")
async def upload_csv_file(file: UploadFile = File(...)):
    """Accepts a CSV file upload, parses columns and summaries, and returns the records."""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        
        # Limit rows to avoid overloading client-side rendering
        if len(df) > 5000:
            df = df.head(5000)
            
        summary = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                summary[col] = {
                    "type": "numeric",
                    "mean": float(df[col].mean()) if not df[col].isnull().all() else None,
                    "min": float(df[col].min()) if not df[col].isnull().all() else None,
                    "max": float(df[col].max()) if not df[col].isnull().all() else None,
                    "missing_count": int(df[col].isnull().sum())
                }
            else:
                summary[col] = {
                    "type": "categorical/date",
                    "unique_count": int(df[col].nunique()),
                    "missing_count": int(df[col].isnull().sum())
                }
                
        return {
            "filename": file.filename,
            "columns": list(df.columns),
            "shape": df.shape,
            "summary": summary,
            "data": df.replace({pd.NA: None, float('nan'): None}).to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to parse CSV: {str(e)}")

@app.post("/api/clean")
def clean_dataset(req: CleanRequest):
    """Cleans a dataset (imputing missing values, removing outliers, scaling)."""
    if not req.data:
        raise HTTPException(status_code=400, detail="No data provided")
        
    df = pd.DataFrame(req.data)
    
    try:
        cleaned_df, removed_outliers, _ = models.clean_and_preprocess(
            df=df,
            columns_to_clean=req.columns,
            impute_method=req.impute_method,
            outlier_threshold=req.outlier_threshold,
            scale_method=req.scale_method
        )
        
        # Regenerate summaries
        summary = {}
        for col in cleaned_df.columns:
            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                summary[col] = {
                    "type": "numeric",
                    "mean": float(cleaned_df[col].mean()) if not cleaned_df[col].isnull().all() else None,
                    "min": float(cleaned_df[col].min()) if not cleaned_df[col].isnull().all() else None,
                    "max": float(cleaned_df[col].max()) if not cleaned_df[col].isnull().all() else None,
                    "missing_count": int(cleaned_df[col].isnull().sum())
                }
            else:
                summary[col] = {
                    "type": "categorical/date",
                    "unique_count": int(cleaned_df[col].nunique()),
                    "missing_count": int(cleaned_df[col].isnull().sum())
                }
                
        return {
            "shape": cleaned_df.shape,
            "removed_outliers": removed_outliers,
            "summary": summary,
            "data": cleaned_df.replace({pd.NA: None, float('nan'): None}).to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data cleaning failed: {str(e)}")

@app.post("/api/train-regression")
def api_train_regression(req: RegressionRequest):
    """Trains a regression model on clean data and returns predictions and metrics."""
    if not req.data:
        raise HTTPException(status_code=400, detail="No data provided")
        
    df = pd.DataFrame(req.data)
    
    # Verify columns exist
    missing_cols = [col for col in req.features + [req.target] if col not in df.columns]
    if missing_cols:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing_cols}")
        
    # Ensure no NaN values in selected columns
    for col in req.features + [req.target]:
        if df[col].isnull().any():
            raise HTTPException(status_code=400, detail=f"Column '{col}' contains missing values. Clean the data first.")
            
    try:
        results = models.train_regression_model(
            df=df,
            features=req.features,
            target=req.target,
            model_type=req.model_type,
            poly_degree=req.poly_degree,
            test_size=req.test_size,
            random_state=req.random_state
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Regression training failed: {str(e)}")

@app.post("/api/train-forecast")
def api_train_forecast(req: ForecastRequest):
    """Trains a time-series model and returns predictions and future forecasts."""
    if not req.data:
        raise HTTPException(status_code=400, detail="No data provided")
        
    df = pd.DataFrame(req.data)
    
    # Verify columns
    if req.time_column not in df.columns or req.value_column not in df.columns:
        raise HTTPException(status_code=400, detail="Time or Value column not found in dataset")
        
    # Drop rows where target is null
    df = df.dropna(subset=[req.value_column]).reset_index(drop=True)
    
    # Sort chronologically by time column
    try:
        df[req.time_column] = pd.to_datetime(df[req.time_column])
        df = df.sort_values(by=req.time_column).reset_index(drop=True)
    except Exception as e:
        # If dates are strings, sort alphabetically or try parsing
        df = df.sort_values(by=req.time_column).reset_index(drop=True)
        
    values = df[req.value_column].values
    
    try:
        results = models.train_timeseries_model(
            y=values,
            model_type=req.model_type,
            seasonal_periods=req.seasonal_periods,
            alpha=req.alpha,
            beta=req.beta,
            gamma=req.gamma,
            forecast_horizon=req.forecast_horizon,
            test_split=req.test_split
        )
        
        # Format dates for forecast
        time_vals = df[req.time_column].tolist()
        
        # Try to infer time interval and generate future dates
        future_times = []
        last_time = time_vals[-1]
        
        if isinstance(last_time, pd.Timestamp):
            # Infer frequency
            inferred_freq = pd.infer_freq(df[req.time_column])
            if inferred_freq is None:
                # Fallback to manual date additions
                # Check diff
                diffs = df[req.time_column].diff().dropna()
                median_diff = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
                
                for h in range(1, req.forecast_horizon + 1):
                    future_times.append((last_time + median_diff * h).strftime('%Y-%m-%d'))
            else:
                future_dates = pd.date_range(start=last_time, periods=req.forecast_horizon + 1, freq=inferred_freq)[1:]
                future_times = [d.strftime('%Y-%m-%d') for d in future_dates]
        else:
            # If time is a number (e.g. index), continue incrementing
            try:
                last_val = float(last_time)
                # Check average gap
                gaps = np.diff([float(x) for x in time_vals])
                med_gap = np.median(gaps) if len(gaps) > 0 else 1.0
                for h in range(1, req.forecast_horizon + 1):
                    future_times.append(str(last_val + med_gap * h))
            except ValueError:
                # Just add indices
                for h in range(1, req.forecast_horizon + 1):
                    future_times.append(f"Future +{h}")
                    
        # Stringify original dates for JSON
        formatted_times = []
        for t in time_vals:
            if isinstance(t, pd.Timestamp):
                formatted_times.append(t.strftime('%Y-%m-%d'))
            else:
                formatted_times.append(str(t))
                
        results["times"] = formatted_times
        results["future_times"] = future_times
        results["actual"] = [float(x) for x in values]
        
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecasting model training failed: {str(e)}")

# Fallback index serve
@app.get("/", response_class=HTMLResponse)
def get_index():
    index_path = "static/index.html"
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return HTMLResponse("<h2>ApexForecast: Static files not yet generated. See static/index.html</h2>")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
