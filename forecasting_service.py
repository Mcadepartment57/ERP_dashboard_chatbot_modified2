# forecasting_service.py
import os
import random
import hashlib
import logging
import joblib
import tempfile
import shutil
from logging.handlers import RotatingFileHandler
from pathlib import Path
from datetime import datetime
from threading import Lock

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
# ---------------------------
# Config & Setup
# ---------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

RETRAIN_MILESTONES = [5, 8, 12]
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Logging
logger = logging.getLogger("forecasting_service")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(LOG_DIR / "forecasting.log", maxBytes=5_000_000, backupCount=5)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)
console = logging.StreamHandler()
console.setFormatter(formatter)
logger.addHandler(console)

# ---------------------------
# Metrics
# ---------------------------
def calculate_metrics(actual, predicted):
    actual, predicted = np.array(actual), np.array(predicted)
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    a, p = actual[mask], predicted[mask]
    if len(a) < 2:
        return {"Accuracy%": 0.0, "MAPE": 100.0, "MAE": 0.0}
    mae = mean_absolute_error(a, p)
    mape = np.mean(np.abs((a - p) / (a + 1e-8))) * 100
    acc = max(0, min(100, 100 - mape))
    return {"MAE": float(mae), "MAPE": float(mape), "Accuracy%": float(acc)}

# ---------------------------
# Feature Engineering (Diwali Spikes!)
# ---------------------------
def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
    df = df.dropna(subset=['ds']).sort_values('ds').reset_index(drop=True)
    df['y'] = pd.to_numeric(df['y'], errors='coerce').fillna(0)

    df['y_log'] = np.log1p(np.maximum(df['y'], 0))

    df['Month'] = df['ds'].dt.month
    df['Quarter'] = df['ds'].dt.quarter
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)

    # Indian Festival Flags
    df['Is_Diwali_Season'] = df['ds'].dt.month.isin([10, 11]).astype(int)
    df['Is_Year_End_Sale'] = (df['ds'].dt.month == 12).astype(int)

    # Trend captures growth over time
    df['Trend'] = np.arange(len(df))

    # Month-level average (teaches model "October is always high")
    month_avg = df.groupby('Month')['y_log'].transform('mean')
    df['Month_Avg'] = month_avg

    # Month-over-month change rate
    df['MoM_Change'] = df['y_log'].pct_change().fillna(0).clip(-2, 2)

    # Lags (short-term only — no Lag_12 so we can work with < 12 months)
    for lag in [1, 2, 3]:
        df[f'Lag_{lag}'] = df['y_log'].shift(lag)

    # Rolling means (shifted by 1 to avoid leakage)
    for w in [3, 6]:
        df[f'RollMean_{w}'] = df['y_log'].shift(1).rolling(w, min_periods=1).mean()

    return df.fillna(0)

# ---------------------------
# Disk-Based Model Store (per company)
# ---------------------------
class DiskModelStore:
    """
    Disk-based model storage with milestone-based retraining.
    - Saves models to models/{company_code}_model.pkl via joblib
    - Retrains at milestones (5, 8, 12 months) — not on a timer
    - Beyond 12 months, retrains only when data hash changes
    - Lightweight in-memory cache to avoid re-reading disk on every request
    - Same API as old ModelCache: get_or_train(company_code, df)
    """
    def __init__(self):
        self._loaded = {}   # company_code -> {model, features, metrics, data_hash, months}
        self._locks = {}    # company_code -> Lock
        self._global_lock = Lock()

    def _get_lock(self, company_code):
        with self._global_lock:
            if company_code not in self._locks:
                self._locks[company_code] = Lock()
            return self._locks[company_code]

    def _model_path(self, company_code):
        return MODEL_DIR / f"{company_code}_model.pkl"

    def _data_hash(self, df):
        raw = df[['ds', 'y']].to_csv(index=False)
        return hashlib.md5(raw.encode()).hexdigest()

    def _next_milestone(self, trained_months):
        """Return the next milestone after trained_months, or None if past all."""
        for m in RETRAIN_MILESTONES:
            if m > trained_months:
                return m
        return None

    def _should_retrain(self, current_months, entry, current_hash):
        """Decide whether to retrain based on milestones and data hash."""
        trained_months = entry['months']

        # Past all milestones — retrain only on data change
        if trained_months >= RETRAIN_MILESTONES[-1]:
            if current_hash != entry['data_hash']:
                return True, "data changed"
            return False, None

        # Check if we've reached the next milestone
        next_ms = self._next_milestone(trained_months)
        if next_ms is not None and current_months >= next_ms:
            return True, f"reached milestone {next_ms}"

        return False, None

    def _save_to_disk(self, company_code, model, features, metrics, data_hash, months):
        """Atomically save model to disk using temp file + move."""
        path = self._model_path(company_code)
        payload = {
            'model': model,
            'features': features,
            'metrics': metrics,
            'data_hash': data_hash,
            'months': months,
        }
        fd, tmp_path = tempfile.mkstemp(suffix='.pkl', dir=MODEL_DIR)
        try:
            os.close(fd)
            joblib.dump(payload, tmp_path)
            shutil.move(tmp_path, path)
            logger.info(f"[DiskModelStore] Saved model for '{company_code}' to disk ({months} months)")
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def _load_from_disk(self, company_code):
        """Load model from disk into memory cache. Returns entry or None."""
        path = self._model_path(company_code)
        if not path.exists():
            return None
        try:
            payload = joblib.load(path)
            entry = {
                'model': payload['model'],
                'features': payload['features'],
                'metrics': payload['metrics'],
                'data_hash': payload['data_hash'],
                'months': payload['months'],
            }
            self._loaded[company_code] = entry
            logger.info(f"[DiskModelStore] HIT (disk) for '{company_code}' ({entry['months']} months)")
            return entry
        except Exception as e:
            logger.warning(f"[DiskModelStore] Failed to load disk model for '{company_code}': {e}")
            return None

    def get_or_train(self, company_code, df):
        """
        Get cached/disk model or train a new one at milestones.
        Returns (model, feature_cols, metrics).
        """
        lock = self._get_lock(company_code)
        with lock:
            current_hash = self._data_hash(df)
            current_months = len(df)

            # 1. Check in-memory cache
            entry = self._loaded.get(company_code)
            if entry is not None:
                needs_retrain, reason = self._should_retrain(current_months, entry, current_hash)
                if not needs_retrain:
                    logger.info(f"[DiskModelStore] HIT (memory) for '{company_code}'")
                    return entry['model'], entry['features'], entry['metrics']
                logger.info(f"[DiskModelStore] Retraining '{company_code}' — {reason}")
            else:
                # 2. Try loading from disk
                entry = self._load_from_disk(company_code)
                if entry is not None:
                    needs_retrain, reason = self._should_retrain(current_months, entry, current_hash)
                    if not needs_retrain:
                        return entry['model'], entry['features'], entry['metrics']
                    logger.info(f"[DiskModelStore] Retraining '{company_code}' — {reason}")

            # 3. Not enough data — serve old model if available
            min_months = RETRAIN_MILESTONES[0]
            if current_months < min_months:
                if entry is not None:
                    logger.info(f"[DiskModelStore] Only {current_months} months for '{company_code}', serving old model")
                    return entry['model'], entry['features'], entry['metrics']
                raise ValueError(f"Need at least {min_months} months of data, got {current_months}")

            # 4. Train new model
            logger.info(f"[DiskModelStore] Training '{company_code}' ({current_months} months)...")
            try:
                model, feature_cols, metrics = train_model_in_memory(df)
            except Exception as e:
                if entry is not None:
                    logger.warning(f"[DiskModelStore] Training failed for '{company_code}', serving old model: {e}")
                    return entry['model'], entry['features'], entry['metrics']
                raise

            # 5. Save to disk (atomic) and update memory cache
            try:
                self._save_to_disk(company_code, model, feature_cols, metrics, current_hash, current_months)
            except Exception as e:
                logger.warning(f"[DiskModelStore] Disk save failed for '{company_code}': {e}")

            self._loaded[company_code] = {
                'model': model,
                'features': feature_cols,
                'metrics': metrics,
                'data_hash': current_hash,
                'months': current_months,
            }
            return model, feature_cols, metrics

    def invalidate(self, company_code):
        """Remove a company's model from memory and disk."""
        with self._global_lock:
            self._loaded.pop(company_code, None)
        path = self._model_path(company_code)
        if path.exists():
            try:
                path.unlink()
            except OSError as e:
                logger.warning(f"[DiskModelStore] Failed to delete model file for '{company_code}': {e}")

    def clear(self):
        """Clear all in-memory models (disk files remain)."""
        with self._global_lock:
            self._loaded.clear()


# Global model store instance
_model_cache = DiskModelStore()


def get_model_cache():
    """Return the global DiskModelStore instance."""
    return _model_cache


# ---------------------------
# In-Memory Training (no disk)
# ---------------------------
def train_model_in_memory(df: pd.DataFrame):
    """Train a model and return it in memory — no disk write."""
    logger.info("Training model in memory...")
    df_feat = create_features(df)

    if len(df_feat) < 5:
        raise ValueError(f"Need at least 5 months of data, got {len(df_feat)}")
    if df_feat['y'].sum() == 0:
        raise ValueError("All sales values are zero — cannot train")

    feature_cols = [c for c in df_feat.columns if c not in ['ds', 'y', 'y_log']]
    X = df_feat[feature_cols].values
    y = df_feat['y_log'].values

    # Time-series split: last 3 months as test set
    split = max(len(df_feat) - 3, 1)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.01,
        reg_lambda=0.5,
        random_state=SEED,
        n_jobs=2,
        early_stopping_rounds=30
    )

    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # Test metrics (out-of-sample — what we report)
    test_pred = np.expm1(model.predict(X_test))
    test_metrics = calculate_metrics(np.expm1(y_test), test_pred)
    logger.info(f"In-memory training done. Test accuracy: {test_metrics['Accuracy%']:.1f}%  MAPE: {test_metrics['MAPE']:.1f}%")

    return model, feature_cols, test_metrics


# ---------------------------
# Simple Forecast for 1-4 months (no ML needed)
# ---------------------------
def simple_forecast(df: pd.DataFrame, periods: int = 3):
    """
    Lightweight forecast when we have < 5 months of data.
    Uses trend extrapolation + seasonal hints.
    Returns (in_sample_df, forecast_df) with same shape as forecast_with_model.
    """
    df = df.copy()
    df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
    df = df.dropna(subset=['ds']).sort_values('ds').reset_index(drop=True)
    df['y'] = pd.to_numeric(df['y'], errors='coerce').fillna(0).astype(float)

    n = len(df)
    values = df['y'].values

    # In-sample "predicted" = actual values (no model to predict with)
    in_sample = pd.DataFrame({'ds': df['ds'], 'yhat': values})

    # Calculate base forecast value and growth
    if n == 1:
        base = values[0]
        growth = 0.0
    else:
        # Linear growth rate per month from recent data
        base = values[-1]
        growth = (values[-1] - values[0]) / (n - 1)

    # Cap growth to avoid wild extrapolation with 2-3 data points
    mean_val = np.mean(values)
    if mean_val > 0:
        max_growth = mean_val * 0.3  # max 30% of mean per step
        growth = np.clip(growth, -max_growth, max_growth)

    if n >= 3:
        freq = pd.infer_freq(df['ds']) or 'MS'
    else:
        freq = 'MS'
    offset = pd.DateOffset(months=1) if 'M' in freq else pd.DateOffset(weeks=1)

    forecasts = []
    last_date = df['ds'].iloc[-1]

    for i in range(1, periods + 1):
        next_date = last_date + offset * i
        pred = base + growth * i
        forecasts.append({'ds': next_date, 'yhat': max(0, pred)})

    # Metrics for simple forecast
    metrics = {
        'Accuracy%': 0.0,
        'MAPE': 0.0,
        'MAE': 0.0,
        'method': 'trend_extrapolation',
        'note': f'Simple forecast based on {n} month(s) of data. Accuracy improves with more data.'
    }

    logger.info(f"Simple forecast: {n} months data -> {periods} periods ahead (base={base:.0f}, growth={growth:.0f}/mo)")

    return in_sample[['ds', 'yhat']], pd.DataFrame(forecasts)[['ds', 'yhat']], metrics


# ---------------------------
# Forecasting (accepts model+features directly)
# ---------------------------
def forecast_with_model(df: pd.DataFrame, model, feature_cols, periods: int = 12):
    """Generate forecast using a provided model and features (no disk access)."""
    # Prepare initial data
    df_feat = create_features(df)
    freq = pd.infer_freq(df_feat['ds']) or 'MS'
    offset = pd.DateOffset(months=1) if 'M' in freq else pd.DateOffset(weeks=1)

    # In-sample predictions
    X = df_feat[feature_cols].values
    insample = pd.DataFrame({'ds': df_feat['ds'], 'yhat': np.expm1(model.predict(X))})

    # Recursive Forecasting Loop
    future_df = df.copy()
    future_df['y'] = pd.to_numeric(future_df['y'], errors='coerce').fillna(0).astype(float)

    forecasts = []

    for _ in range(periods):
        last_date = future_df['ds'].iloc[-1]
        next_date = last_date + offset

        new_row = pd.DataFrame({'ds': [next_date], 'y': [0]})
        future_df = pd.concat([future_df, new_row], ignore_index=True)

        df_feat_updated = create_features(future_df)

        last_row_feat = df_feat_updated.iloc[[-1]][feature_cols]
        X_next = last_row_feat.values

        pred_log = model.predict(X_next)[0]
        pred_val = np.expm1(pred_log)

        future_df.iloc[-1, future_df.columns.get_loc('y')] = float(pred_val)

        forecasts.append({'ds': next_date, 'yhat': max(0, pred_val)})

    return insample[['ds', 'yhat']], pd.DataFrame(forecasts)[['ds', 'yhat']]
