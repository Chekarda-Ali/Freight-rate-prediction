"""Train the final model on all labeled data (Jan-Oct 2025) and write predictions.

Outputs
-------
validation_predictions.csv                 load_id,predicted_rate   (12,000 rows)
outputs/december_chart_predictions.csv     completed december_chart_inputs.csv (31 rows)

Run:  python src/train_predict.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from features import build_reference, load_frames, make_features, to_model_frame
from model import FreightRateModel

warnings.filterwarnings("ignore")


def main():
    train, valid, dec = load_frames()
    ref = build_reference(train, valid)  # label-free daily market signal + route distances

    X_tr, cats = to_model_frame(make_features(train, ref))
    model = FreightRateModel().fit(X_tr, train["posted_rate"].values, train["date"])
    print(f"trained on {len(train):,} rows ({model.n_trimmed_} anomalous quotes trimmed); "
          f"drift slope = {model.slope_ * 30:+.4f} log-points / 30 days")

    # ---- validation (Nov-Dec 2025) ----
    X_va, _ = to_model_frame(make_features(valid, ref), cats)
    pred = model.predict(X_va, valid["date"])
    template = pd.read_csv("data/validation_predictions_template.csv")
    out = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": np.round(pred, 2)})
    out = template[["load_id"]].merge(out, on="load_id", how="left")  # keep template order
    assert out["predicted_rate"].notna().all() and (out["predicted_rate"] > 0).all()
    assert len(out) == 12_000 and out["load_id"].is_unique
    out.to_csv("validation_predictions.csv", index=False)
    print("validation_predictions.csv:", out.shape, "| mean rate", round(out.predicted_rate.mean(), 1))

    # ---- fixed December chart (Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb) ----
    X_dec, _ = to_model_frame(make_features(dec, ref), cats)
    dec_out = dec[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    dec_out["predicted_rate"] = np.round(model.predict(X_dec, dec["date"]), 2)
    dec_out["date"] = dec_out["date"].dt.strftime("%Y-%m-%d")
    dec_out.to_csv("outputs/december_chart_predictions.csv", index=False)
    print(dec_out[["date", "predicted_rate"]].describe().T if False else dec_out.predicted_rate.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
