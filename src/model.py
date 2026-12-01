"""Final model: detrended, outlier-robust LightGBM on log(posted_rate).

Pipeline
--------
1. Trim training rows whose rate-per-mile is wildly off the norm for their
   equipment type (≈1.5% of rows are anomalous quotes; they are noise, not signal).
2. Estimate the slow *level drift* of rates over time with a low-capacity
   spline-ridge model (residual of that model vs. date), fit a straight line to
   the last 120 days (slope used undamped; damping 0.75/1.0/1.5 compared in CV). Trees cannot extrapolate in time and
   the daily market features almost identify a date, so without this step the
   forecast for the next 2 months is biased low.
3. Fit LightGBM on the *detrended* log rate (L2 + Huber variants, 3 seeds each,
   geometric-mean blend) and add the extrapolated drift back at prediction time.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer
from sklearn.compose import ColumnTransformer

SEED = 42
T0 = pd.Timestamp("2025-01-01")
SPLINE_COLS = ["log_route_dist", "weight", "market_index", "quote_signal", "mi_day",
               "mi_roll7", "mi_roll28", "mi_dev", "qs_dev"]


def day_index(dates: pd.Series) -> np.ndarray:
    return (pd.to_datetime(dates) - T0).dt.days.values.astype(float)


def lgb_model(objective="regression", seed=SEED, **kw):
    params = dict(
        objective=objective, n_estimators=1500, learning_rate=0.03, num_leaves=31,
        min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=2,
    )
    params.update(kw)
    return lgb.LGBMRegressor(**params)


def trim_mask(x: pd.DataFrame, log_rate: np.ndarray, k: float = 4.0) -> np.ndarray:
    """True for rows to keep. Robust (median/MAD) z-score of log rate-per-mile within equipment type."""
    lrpm = log_rate - np.log(x["route_dist"].values)
    g = x["equipment"].astype(str).values
    s = pd.Series(lrpm)
    med = s.groupby(g).transform("median").values
    mad = pd.Series(np.abs(lrpm - med)).groupby(g).transform("median").values
    return np.abs(lrpm - med) < k * 1.4826 * mad


def _spline_ridge() -> object:
    ct = ColumnTransformer([
        ("s", SplineTransformer(n_knots=8, degree=3), SPLINE_COLS),
        ("c", OneHotEncoder(handle_unknown="ignore"), ["equipment", "dow"]),
        ("p", OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery"]),
    ])
    return make_pipeline(ct, Ridge(alpha=1.0))


class FreightRateModel:
    def __init__(self, drift_window=120, drift_damp=1.0, trim_k=4.0, seeds=(42, 7, 123), use_drift=True, use_trim=True):
        self.drift_window, self.drift_damp, self.trim_k = drift_window, drift_damp, trim_k
        self.seeds, self.use_drift, self.use_trim = seeds, use_drift, use_trim

    def fit(self, X: pd.DataFrame, rate: np.ndarray, dates: pd.Series):
        y = np.log(np.asarray(rate, float))
        keep = trim_mask(X, y, self.trim_k) if self.use_trim else np.ones(len(y), bool)
        self.n_trimmed_ = int((~keep).sum())
        t = day_index(dates)[keep]
        Xk, yk = X[keep], y[keep]
        self.t_max_ = t.max()
        self.slope_ = 0.0
        if self.use_drift:
            Xs = self._fill(Xk)
            off = np.log(Xk["route_dist"].values)
            ridge = _spline_ridge().fit(Xs, yk - off)
            res = (yk - off) - ridge.predict(Xs)
            sel = t >= self.t_max_ - self.drift_window
            slope, _ = np.polyfit(t[sel], res[sel], 1)
            self.slope_ = float(slope) * self.drift_damp
        yd = yk - self.slope_ * (t - self.t_max_)
        self.models_ = []
        for s in self.seeds:
            self.models_.append(lgb_model("regression", seed=s).fit(Xk, yd))
            self.models_.append(lgb_model("huber", seed=s, alpha=0.3).fit(Xk, yd))
        return self

    @staticmethod
    def _fill(x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        x["weight"] = x["weight"].fillna(31_000.0)
        return x

    def predict(self, X: pd.DataFrame, dates: pd.Series) -> np.ndarray:
        t = day_index(dates)
        log_pred = np.mean([m.predict(X) for m in self.models_], axis=0)
        return np.exp(log_pred + self.slope_ * (t - self.t_max_))
