"""Figures used in the report. Run after experiments.py:  python src/make_figures.py"""
from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import build_reference, load_frames, make_features, to_model_frame
from model import FreightRateModel, _spline_ridge, trim_mask

warnings.filterwarnings("ignore")
TEAL, GREY, ORANGE, RED = "#064A56", "#8FA3A8", "#E07A2E", "#B5372F"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def main():
    train, valid, _ = load_frames()
    ref = build_reference(train, valid)
    X, _ = to_model_frame(make_features(train, ref))
    rate = train.posted_rate.values
    y = np.log(rate)

    # 1) split schematic + daily market index
    fig, ax = plt.subplots(figsize=(9, 3.2))
    daily = ref["daily"]
    ax.plot(daily.index, daily.mi_day, color=TEAL, lw=1.2)
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-10-31"), color=TEAL, alpha=0.06)
    ax.axvspan(pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-31"), color=ORANGE, alpha=0.12)
    for s, e, c in [("2025-07-01", "2025-08-31", GREY), ("2025-09-01", "2025-10-31", RED)]:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=c, alpha=0.25)
    top = daily.mi_day.max()
    ax.set_ylim(daily.mi_day.min() * 0.93, top * 1.2)
    ax.text(pd.Timestamp("2025-01-10"), top * 1.12, "Labeled: train_test.csv (Jan-Oct)", fontsize=9, color=TEAL)
    ax.text(pd.Timestamp("2025-11-03"), top * 1.12, "validation.csv\n(Nov-Dec, no labels)", fontsize=9, color=ORANGE, va="center")
    ax.text(pd.Timestamp("2025-09-03"), top * 1.12, "CV fold 3 test\n(Sep-Oct)", fontsize=8, color=RED, va="center")
    ax.text(pd.Timestamp("2025-07-03"), top * 1.12, "CV fold 2\ntest", fontsize=8, color="#5C6F73", va="center")
    ax.set_ylabel("Daily mean market_index")
    ax.set_title("Time-based split: labeled data ends 31 Oct, predictions are for Nov-Dec", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig("outputs/fig_split.png", dpi=170); plt.close(fig)

    # 2) hidden drift: residual of a low-capacity model by month
    keep = trim_mask(X, y)
    Xs = X.copy(); Xs["weight"] = Xs.weight.fillna(31000.0)
    off = np.log(X.route_dist.values)
    m = _spline_ridge().fit(Xs[keep], (y - off)[keep])
    res = pd.Series(((y - off) - m.predict(Xs))[keep], index=train.date[keep].values)
    wk = res.resample("W").mean()
    mo = res.groupby(res.index.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(wk.index, wk.values * 100, color=GREY, lw=1.2, label="weekly mean residual")
    ax.plot(mo.index.to_timestamp() + pd.Timedelta(days=14), mo.values * 100, color=TEAL, marker="o", lw=2, label="monthly mean")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("Residual (% of rate)")
    ax.set_title("Hidden upward drift in rates not explained by features (Jan -> Oct)", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("outputs/fig_drift.png", dpi=170); plt.close(fig)

    # 3) CV summary bars
    s = pd.read_csv("outputs/cv_results_summary.csv")
    s = s[s.subset == "clean"].copy()
    s["label"] = s.model.str.replace(r"^\d_", "", regex=True).str.replace("_", " ")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    colors = [GREY] * (len(s) - 1) + [TEAL]
    ax.barh(s.label, s["MAPE%"], color=colors)
    for i, v in enumerate(s["MAPE%"]):
        ax.text(v + 0.1, i, f"{v:.2f}%", va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_xlabel("MAPE % (mean of 3 time folds, plausible quotes)")
    ax.set_title("Walk-forward validation: each step adds accuracy", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig("outputs/fig_cv.png", dpi=170); plt.close(fig)

    # 4) last fold: predicted vs actual + error by day
    tr = (train.date < "2025-09-01").values
    te = ((train.date >= "2025-09-01") & (train.date < "2025-11-01")).values
    fm = FreightRateModel().fit(X[tr], rate[tr], train.date[tr])
    p = fm.predict(X[te], train.date[te])
    r = rate[te]
    rpm = r / X.loc[te, "route_dist"].values
    ok = (rpm > 1) & (rpm < 5)
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axs[0].scatter(r[ok], p[ok], s=2, alpha=0.25, color=TEAL)
    lim = [0, np.percentile(r[ok], 99.8)]
    axs[0].plot(lim, lim, color=RED, lw=1)
    axs[0].set(xlim=lim, ylim=lim, xlabel="Actual rate ($)", ylabel="Predicted ($)", title="Sep-Oct holdout (plausible quotes)")
    e = pd.Series(np.log(p / r), index=train.date[te].values)
    d = e[ok].groupby(level=0).mean() * 100
    axs[1].plot(d.index, d.values, color=TEAL, lw=1.5)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set(ylabel="Mean bias (% of rate)", title="Daily bias on holdout")
    axs[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig("outputs/fig_holdout.png", dpi=170); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
