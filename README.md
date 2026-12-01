# Freight Rate Prediction

Predict the posted rate of a freight load (`posted_rate`) from route, equipment, weight, date and two
daily market signals. Train on Jan–Oct 2025 (`train_test.csv`), predict Nov–Dec 2025 (`validation.csv`),
and forecast a fixed December lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb).

**Result (walk-forward CV, 3 time folds, plausible quotes):** MAPE 2.06 % (median abs. error 1.48 %) vs
8.4 % for a naive rate-per-mile baseline. On the Sep–Oct fold (closest analogue to the Nov–Dec target):
MAPE 1.65 %.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the files provided by Spotter in `data/` with these names (underscores):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

## Run

```bash
python src/train_predict.py      # ~1 min  -> validation_predictions.csv, outputs/december_chart_predictions.csv
python score.py --predictions validation_predictions.csv \
                --december-predictions outputs/december_chart_predictions.csv
                                 # validates both files, writes scorer_results/candidate_december.png

python src/experiments.py        # ~5 min  walk-forward CV and model comparison -> outputs/cv_results_*.csv
python src/make_figures.py       # report figures -> outputs/fig_*.png
python src/make_report.py        # report PDF
./run_all.sh                     # everything above in order
```

All randomness is seeded (LightGBM seeds 42/7/123), so results are reproducible.

## Layout

| Path | Purpose |
|---|---|
| `src/features.py` | Cleaning + label-free feature engineering, daily market-signal tables |
| `src/model.py` | `FreightRateModel`: outlier trimming, drift estimate, LightGBM ensemble |
| `src/experiments.py` | Walk-forward CV comparing baselines vs the final model |
| `src/train_predict.py` | Fit on all labeled data, write submission files |
| `src/make_figures.py`, `src/make_report.py` | Figures and PDF report |
| `score.py` | Provided scorer (unchanged) |

## Approach in brief

1. **Split by time, never at random.** Labeled data is Jan–Oct, targets are Nov–Dec, so validation is
   expanding-window walk-forward (train → next 2 months); the last fold (train Jan–Aug, test Sep–Oct) is the
   closest rehearsal of the real task.
2. **Data quality:** negative weights (sign flips, 0.6 %) → absolute value; weights capped at 47,500 (2.5 %)
   → flagged; missing weight (0.6 %) kept as NaN; missing `market_index` (0.8 %) → imputed with that day's
   mean; per-load `distance` noise (±2 % within a route) → stabilised with the route median;
   ~1.6 % anomalous quotes (≈0.3 to 14 $/mile) → trimmed from training with a robust per-equipment MAD rule.
3. **Features:** log route distance, equipment, weight (+flags), `market_index`, `quote_signal` (U-shaped
   effect), daily market aggregates and rolling means (label-free, known for the whole of Nov–Dec),
   day-of-week, origin/destination. No month / day-of-year (cannot extrapolate to Nov–Dec).
4. **Hidden drift:** a low-capacity spline model shows rates drifting upward through the year even after
   controlling for features. Trees can't extrapolate in time, so the drift is estimated from the last 120 days,
   removed from the target before fitting and added back at prediction. This halves the Sep–Oct error.
5. **Model:** LightGBM on `log(rate)`, L2 + Huber objectives × 3 seeds, geometric-mean blend.

Rationale, ablations and figures are in the PDF report.
