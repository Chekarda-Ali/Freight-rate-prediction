"""Time-aware model comparison on train_test.csv (Jan-Oct 2025).

validation.csv covers Nov-Dec 2025, i.e. the *future*. So we never shuffle:
each fold trains on the past and tests on the following two months
(expanding window). Results go to outputs/cv_results_*.csv.

Run:  python src/experiments.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from features import build_reference, load_frames, make_features, to_model_frame
from model import FreightRateModel, lgb_model, trim_mask

warnings.filterwarnings("ignore")

FOLDS = [  # (train rows: date < start,  test window [start, end))
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),  # closest analogue to the Nov-Dec target
]


def metrics(y_true, y_pred):
    err = y_pred - y_true
    ape = np.abs(err) / y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE%": float(ape.mean() * 100),
        "MedAPE%": float(np.median(ape) * 100),
        "R2": float(1 - (err**2).sum() / ((y_true - y_true.mean()) ** 2).sum()),
    }


def ridge_log(xtr, ytr, xte):
    def prep(x):
        z = pd.DataFrame({
            "ld": np.log(x["route_dist"]), "ld2": np.log(x["route_dist"]) ** 2,
            "w": x["weight"].fillna(31000) / 1e4, "mi": x["market_index"], "qs": x["quote_signal"],
            "qs_abs": x["qs_abs_dev"], "short": x["short_haul"],
        })
        return pd.concat([z, pd.get_dummies(x["equipment"].astype(str), dtype=float)], axis=1)
    a, b = prep(xtr), prep(xte)
    sc = StandardScaler().fit(a)
    return np.exp(Ridge(alpha=1.0).fit(sc.transform(a), ytr).predict(sc.transform(b)))


def main():
    train, valid, _ = load_frames()
    ref = build_reference(train, valid)
    X, _ = to_model_frame(make_features(train, ref))
    rate = train["posted_rate"].values
    y = np.log(rate)

    rows = []
    for tr_end, te_end in FOLDS:
        tr = (train.date < tr_end).values
        te = ((train.date >= tr_end) & (train.date < te_end)).values
        xtr, xte, ytr, rte = X[tr], X[te], y[tr], rate[te]
        rpm = rte / xte["route_dist"].values
        clean = (rpm > 1.0) & (rpm < 5.0)  # plausible quotes (anomalous ones are ~1.5% of rows)

        preds = {}
        rpm_tr = pd.Series(np.exp(ytr) / xtr["route_dist"].values).groupby(xtr["equipment"].astype(str).values).median()
        preds["1_naive_equipment_rpm_x_dist"] = xte["route_dist"].values * xte["equipment"].astype(str).map(rpm_tr).values
        preds["2_ridge_log"] = ridge_log(xtr, ytr, xte)
        preds["3_lgbm_l2_raw"] = np.exp(lgb_model(colsample_bytree=0.8).fit(xtr, ytr).predict(xte))
        keep = trim_mask(xtr, ytr)
        preds["4_lgbm_l2_trimmed"] = np.exp(lgb_model(colsample_bytree=0.8).fit(xtr[keep], ytr[keep]).predict(xte))
        dts_tr, dts_te = train.date[tr], train.date[te]
        preds["5_final_no_drift"] = FreightRateModel(use_drift=False).fit(xtr, rate[tr], dts_tr).predict(xte, dts_te)
        fm = FreightRateModel().fit(xtr, rate[tr], dts_tr)
        preds["6_final (trim+drift+ensemble)"] = fm.predict(xte, dts_te)

        tag = f"{tr_end[:7]}..{te_end[:7]}"
        for name, p in preds.items():
            rows.append({"fold": tag, "model": name, "subset": "all", **metrics(rte, p)})
            rows.append({"fold": tag, "model": name, "subset": "clean", **metrics(rte[clean], p[clean])})
        print(f"fold {tag}: train={tr.sum()} test={te.sum()} drift_slope/day={fm.slope_:.5f}", flush=True)

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    summary = res.groupby(["subset", "model"])[["MAE", "RMSE", "MAPE%", "MedAPE%", "R2"]].mean().round(3)
    print("\nMean over folds:\n", summary)
    last = res[res.fold.str.startswith("2025-09")].set_index(["subset", "model"]).drop(columns="fold").round(3)
    print("\nLast fold only (train Jan-Aug -> test Sep-Oct):\n", last)
    res.to_csv("outputs/cv_results_by_fold.csv", index=False)
    summary.to_csv("outputs/cv_results_summary.csv")
    last.to_csv("outputs/cv_results_last_fold.csv")


if __name__ == "__main__":
    main()
