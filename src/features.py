"""Cleaning + feature engineering for the freight-rate challenge.

Everything here is label-free (it only uses load features), so it is safe to
fit on train + validation + December rows together: no target leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MAX_WEIGHT = 47_500.0  # weights are clipped at this value in the raw data
CAT_COLS = ["equipment", "pickup", "delivery", "route"]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def load_frames(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train_test.csv", parse_dates=["date"])
    valid = pd.read_csv(f"{data_dir}/validation.csv", parse_dates=["date"])
    dec = pd.read_csv(f"{data_dir}/december_chart_inputs.csv", parse_dates=["date"])
    # December chart rows only carry route/equipment/weight/date. Geography is a
    # fixed property of a city, so fill coordinates from the labeled data.
    for side in ("pickup", "delivery"):
        coords = train.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
        dec = dec.join(coords, on=side)
    return train, valid, dec


def build_reference(*frames: pd.DataFrame) -> dict:
    """Label-free lookup tables built from every available load (train+val).

    * route_dist: median distance per (pickup, delivery) route. Raw `distance`
      has a small share of inflated values; the route median is a robust proxy.
    * daily: per-date mean market_index / quote_signal and their rolling means.
      The daily market signal is the main time driver, and it is observed for
      the validation period and for December, so no extrapolation is needed.
    """
    allx = pd.concat([f[["pickup", "delivery", "distance", "date", "market_index", "quote_signal"]] for f in frames if "market_index" in f])
    route_dist = allx.groupby(["pickup", "delivery"]).distance.median().rename("route_dist")

    daily = allx.groupby("date").agg(mi_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full)
    daily = daily.interpolate(limit_direction="both")
    daily["mi_day_l1"] = daily.mi_day.shift(1).bfill()
    daily["mi_day_f1"] = daily.mi_day.shift(-1).ffill()
    daily["mi_roll7"] = daily.mi_day.rolling(7, min_periods=1, center=True).mean()
    daily["mi_roll28"] = daily.mi_day.rolling(28, min_periods=1, center=True).mean()
    daily["qs_roll7"] = daily.qs_day.rolling(7, min_periods=1, center=True).mean()
    daily.index.name = "date"
    return {"route_dist": route_dist, "daily": daily}


def make_features(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["equipment"] = df["equipment"]
    x["pickup"] = df["pickup"]
    x["delivery"] = df["delivery"]
    x["route"] = df["pickup"] + ">" + df["delivery"]

    # ---- distance (robust version + raw + sanity ratio) ----
    rd = df.join(ref["route_dist"], on=["pickup", "delivery"])["route_dist"]
    x["distance"] = df["distance"]
    x["route_dist"] = rd
    x["log_route_dist"] = np.log(rd)
    x["dist_ratio"] = df["distance"] / rd
    if "pickup_lat" in df:
        hav = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
        x["hav"] = hav
        x["circuity"] = df["distance"] / hav
        x["pickup_lat"], x["pickup_lon"] = df.pickup_lat, df.pickup_lon
        x["delivery_lat"], x["delivery_lon"] = df.delivery_lat, df.delivery_lon
    x["short_haul"] = (rd < 250).astype(int)

    # ---- weight: sign flips, clipping, missing ----
    w = df["weight"]
    x["weight"] = w.abs()  # NaN stays NaN (LightGBM handles it natively)
    x["weight_neg"] = (w < 0).astype(int)
    x["weight_capped"] = (w.abs() >= MAX_WEIGHT).astype(int)
    x["weight_missing"] = w.isna().astype(int)

    # ---- market signals ----
    d = ref["daily"].reindex(df["date"]).reset_index(drop=True)
    d.index = df.index
    mi = df["market_index"] if "market_index" in df else pd.Series(np.nan, index=df.index)
    x["mi_missing"] = mi.isna().astype(int) if "market_index" in df else 0
    x["market_index"] = mi.fillna(d["mi_day"])  # impute from same-day mean
    for c in ["mi_day", "qs_day", "mi_day_l1", "mi_day_f1", "mi_roll7", "mi_roll28", "qs_roll7"]:
        x[c] = d[c]
    x["mi_dev"] = x["market_index"] - x["mi_day"]
    x["mi_trend"] = x["mi_day"] - x["mi_roll28"]
    x["quote_signal"] = df["quote_signal"] if "quote_signal" in df else d["qs_day"]
    x["qs_dev"] = x["quote_signal"] - x["qs_day"]
    x["qs_abs_dev"] = (x["quote_signal"] - 2.05).abs()  # rate vs quote_signal is U-shaped

    # ---- calendar (no month/day-of-year: they cannot extrapolate to Nov/Dec) ----
    x["dow"] = df["date"].dt.dayofweek
    x["is_weekend"] = (x["dow"] >= 5).astype(int)
    return x


def to_model_frame(x: pd.DataFrame, categories: dict | None = None):
    x = x.copy()
    if categories is None:
        categories = {c: sorted(x[c].unique()) for c in CAT_COLS}
    for c in CAT_COLS:
        x[c] = pd.Categorical(x[c], categories=categories[c])
    return x, categories
