"""ML forecasting models: Random Forest, Linear Regression, Exponential Smoothing."""
import warnings
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

FEATURE_COLS = [
    "day_of_week", "month", "day_of_year", "week_of_year",
    "quarter", "is_weekend", "t",
    "lag_7", "lag_14", "lag_30",
    "rolling_7d", "rolling_30d",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer time-based features from a daily sales DataFrame."""
    df = df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = df.set_index("sale_date").sort_index()

    df["day_of_week"]  = df.index.dayofweek
    df["month"]        = df.index.month
    df["day_of_year"]  = df.index.dayofyear
    df["week_of_year"] = df.index.isocalendar().week.astype(int)
    df["quarter"]      = df.index.quarter
    df["is_weekend"]   = (df.index.dayofweek >= 5).astype(int)
    df["t"]            = np.arange(len(df))

    for lag in [7, 14, 30]:
        df[f"lag_{lag}"] = df["revenue"].shift(lag)
    df["rolling_7d"]  = df["revenue"].shift(1).rolling(7).mean()
    df["rolling_30d"] = df["revenue"].shift(1).rolling(30).mean()

    return df.dropna()


def _future_frame(last_date: pd.Timestamp, n_train: int, periods: int,
                  last_revenue: pd.Series) -> pd.DataFrame:
    """Build a feature DataFrame for future dates (no actual revenue)."""
    idx = pd.date_range(start=last_date + timedelta(days=1), periods=periods)
    df = pd.DataFrame(index=idx)
    df["day_of_week"]  = df.index.dayofweek
    df["month"]        = df.index.month
    df["day_of_year"]  = df.index.dayofyear
    df["week_of_year"] = df.index.isocalendar().week.astype(int)
    df["quarter"]      = df.index.quarter
    df["is_weekend"]   = (df.index.dayofweek >= 5).astype(int)
    df["t"]            = np.arange(n_train, n_train + periods)
    df["lag_7"]        = last_revenue.iloc[-7:].mean()
    df["lag_14"]       = last_revenue.iloc[-14:].mean()
    df["lag_30"]       = last_revenue.iloc[-30:].mean()
    df["rolling_7d"]   = last_revenue.iloc[-7:].mean()
    df["rolling_30d"]  = last_revenue.iloc[-30:].mean()
    return df


def _metrics(y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}


# ── Random Forest ─────────────────────────────────────────────────────────────

def train_random_forest(df: pd.DataFrame) -> tuple:
    X, y = df[FEATURE_COLS], df["revenue"]
    split = int(len(df) * 0.85)
    model = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X.iloc[:split], y.iloc[:split])
    metrics = _metrics(y.iloc[split:].values, model.predict(X.iloc[split:]))
    return model, metrics


def forecast_rf(model, df: pd.DataFrame, periods: int = 90) -> pd.DataFrame:
    future = _future_frame(df.index[-1], len(df), periods, df["revenue"])
    preds  = model.predict(future[FEATURE_COLS])
    resid_std = np.std(df["revenue"].values - model.predict(df[FEATURE_COLS]))
    return pd.DataFrame({
        "date":     future.index,
        "forecast": np.maximum(preds, 0),
        "lower":    np.maximum(preds - 1.96 * resid_std, 0),
        "upper":    preds + 1.96 * resid_std,
    })


# ── Linear Regression (polynomial features) ──────────────────────────────────

LR_COLS = ["t", "month", "is_weekend", "quarter", "day_of_week"]


def train_linear_regression(df: pd.DataFrame) -> tuple:
    X, y = df[LR_COLS], df["revenue"]
    split = int(len(df) * 0.85)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_tr = poly.fit_transform(X.iloc[:split])
    X_te = poly.transform(X.iloc[split:])
    model = LinearRegression()
    model.fit(X_tr, y.iloc[:split])
    metrics = _metrics(y.iloc[split:].values, model.predict(X_te))
    return (model, poly), metrics


def forecast_lr(model_poly: tuple, df: pd.DataFrame, periods: int = 90) -> pd.DataFrame:
    model, poly = model_poly
    future = _future_frame(df.index[-1], len(df), periods, df["revenue"])
    X_fut  = poly.transform(future[LR_COLS])
    preds  = model.predict(X_fut)
    X_tr   = poly.transform(df[LR_COLS])
    resid_std = np.std(df["revenue"].values - model.predict(X_tr))
    return pd.DataFrame({
        "date":     future.index,
        "forecast": np.maximum(preds, 0),
        "lower":    np.maximum(preds - 1.96 * resid_std, 0),
        "upper":    preds + 1.96 * resid_std,
    })


# ── Exponential Smoothing (Holt-Winters) ─────────────────────────────────────

def train_and_forecast_ets(series: pd.Series, periods: int = 90) -> tuple:
    if not HAS_STATSMODELS:
        raise ImportError("statsmodels is required for Exponential Smoothing.")

    series = series.asfreq("D").interpolate()
    split = int(len(series) * 0.85)

    test_model = ExponentialSmoothing(
        series.iloc[:split], trend="add", seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    test_pred = test_model.forecast(len(series) - split)
    metrics = _metrics(series.iloc[split:].values, test_pred.values)

    full_model = ExponentialSmoothing(
        series, trend="add", seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    forecast = full_model.forecast(periods)
    resid_std = np.std(full_model.resid)

    future_dates = pd.date_range(
        start=series.index[-1] + timedelta(days=1), periods=periods
    )
    forecast_df = pd.DataFrame({
        "date":     future_dates,
        "forecast": np.maximum(forecast.values, 0),
        "lower":    np.maximum(forecast.values - 1.96 * resid_std, 0),
        "upper":    forecast.values + 1.96 * resid_std,
    })
    return forecast_df, metrics
