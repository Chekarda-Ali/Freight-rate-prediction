#!/usr/bin/env bash
# Reproduce everything: CV results, final predictions, scorer chart, report figures.
set -euo pipefail
cd "$(dirname "$0")"
python src/experiments.py          # walk-forward CV  -> outputs/cv_results_*.csv   (~5 min)
python src/train_predict.py        # final fit        -> validation_predictions.csv, outputs/december_chart_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_predictions.csv
python src/make_figures.py         # report figures   -> outputs/fig_*.png
