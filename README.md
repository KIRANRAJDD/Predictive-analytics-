# ApexForecast | Interactive Predictive Analytics Studio

ApexForecast is a premium, interactive web application built with **FastAPI** (Python backend) and a sleek, modern **glassmorphic dashboard** (Tailwind CSS, Chart.js, Lucide Icons). 

It allows users to load historical time-series or multi-variable regression datasets, clean and preprocess them (handle missing values, filter outliers, scale indices), fit advanced machine learning/time-series forecasting models, evaluate accuracy metrics (MAE, RMSE, MAPE, $R^2$), and visually explore predictions and future forecasts.

---

## 🚀 Key Features

* **Data Profiling & Preprocessing**:
  - Auto-calculated summary statistics for uploaded datasets.
  - Interactive handling of missing values (Mean, Median, Mode, Forward Fill, Backward Fill, Row drop).
  - Outlier detection and filtering using Z-score thresholds.
  - Min-Max or Standard feature scaling.
* **Regression Models**:
  - Ordinary Least Squares (OLS) Linear Regression.
  - Ridge Regression (L2 regularization to prevent overfitting).
  - Polynomial Regression (up to degree 5 to capture curved trends).
  - Random Forest Regressor (ensemble decision trees for non-linear interactions).
* **Time-Series Forecasting**:
  - Simple Exponential Smoothing (SES) for trendless data.
  - Holt's Linear Trend (Double Exponential Smoothing) for linear growth/decline.
  - Holt-Winters Triple Exponential Smoothing (Additive Seasonality) for cyclical seasonal patterns.
  - Moving/Rolling Average baseline.
* **Stunning Visualizations**:
  - Interactive line charts powered by Chart.js comparing actual values, validation predictions on test splits, and future forecasts.
  - Automatic feature weight/importance bar charts and parameter estimates.
* **Educational Theory Panel**:
  - Formulas, descriptions, and structural steps explaining the data science workflow.
* **Exportable Results**:
  - Client-side prediction alignment and CSV export.

---

## 🛠️ Tech Stack

* **Backend**: FastAPI, Uvicorn, Pandas, NumPy, Scikit-Learn, SciPy
* **Frontend**: HTML5, Vanilla CSS (Custom Glassmorphism), Tailwind CSS CDN, Chart.js CDN, Lucide Icons

---

## 📦 Getting Started

### 1. Install Dependencies
Make sure you have Python 3.10+ installed. Install the required packages:
```bash
pip install -r requirements.txt
```

### 2. Generate Sample Datasets
Run the generator script to create standard sample datasets (website traffic, monthly retail sales, housing prices):
```bash
python generate_sample_data.py
```

### 3. Run Unit Tests
Verify all model math and cleaning operations work correctly:
```bash
python test_models.py
```

### 4. Start the Application Server
Run the FastAPI app using Uvicorn:
```bash
python main.py
```

Open your web browser and navigate to:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 📚 Machine Learning Workflow
1. **Upload / Load Dataset**: Choose a preloaded dataset or drag-and-drop your own CSV.
2. **Preprocess**: Clean missing entries and outliers, and click **Preprocess Dataset**.
3. **Configure Model**: Select model type, map date/metric or feature/target columns, adjust hyperparameters (split ratio, polynomial degree, season periods, forecast horizon), and click **Train & Forecast**.
4. **Evaluate & Visualise**: Review accuracy metrics and feature weights, visualize the prediction split and horizon, and export predictions.
