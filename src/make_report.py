"""Build the PDF report. Run after experiments.py, train_predict.py, score.py and make_figures.py."""
from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TEAL = colors.HexColor("#064A56")
styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Title"], textColor=TEAL, fontSize=20, leading=24, alignment=0, spaceAfter=4)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=TEAL, fontSize=13, spaceBefore=10, spaceAfter=4, keepWithNext=1)
BODY = ParagraphStyle("B", parent=styles["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=4)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.3, leading=11, textColor=colors.HexColor("#455A60"))
BUL = ParagraphStyle("BUL", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2)
CELL = ParagraphStyle("C", parent=BODY, fontSize=8.4, leading=10.4, spaceAfter=0)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9D6D9")),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), TEAL))
    if zebra:
        st += [("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F2F6F7")) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def img(path, width=6.9 * inch):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(path, width=width, height=width * h / w)


def main():
    summ = pd.read_csv("outputs/cv_results_summary.csv")
    last = pd.read_csv("outputs/cv_results_last_fold.csv")
    dec = pd.read_csv("outputs/december_chart_predictions.csv")

    def row(df, subset, key):
        r = df[(df.subset == subset) & df.model.str.startswith(key)].iloc[0]
        return r

    names = {"1": "Naive: equipment median rate/mile × distance", "2": "Ridge on log rate (linear)",
             "3": "LightGBM on log rate, raw data", "4": "LightGBM + anomaly trimming",
             "5": "Final pipeline without drift correction", "6": "<b>Final: trimming + drift correction + ensemble</b>"}
    res_rows = [["Model", "MAPE %", "Median APE %", "MAE ($)", "RMSE ($)", "R-sq.", "Sep–Oct fold MAPE %"]]
    for k, n in names.items():
        r = row(summ, "clean", k)
        l = row(last, "clean", k)
        res_rows.append([n, f"{r['MAPE%']:.2f}", f"{r['MedAPE%']:.2f}", f"{r['MAE']:.0f}", f"{r['RMSE']:.0f}", f"{r['R2']:.3f}", f"{l['MAPE%']:.2f}"])
    fin_all = row(summ, "all", "6")
    fin_clean = row(summ, "clean", "6")
    fin_last = row(last, "clean", "6")

    doc = SimpleDocTemplate("Freight_Rate_Report.pdf", pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch, title="Freight Rate ML Assessment - Report",
                            author="Ali")
    s = []
    s += [Paragraph("Freight Rate Prediction: Validation Approach and December Forecast", H1),
          Paragraph("Machine Learning Engineer assessment · Candidate: Ali", SMALL), Spacer(1, 6)]

    s += [Paragraph("1. Summary", H2)]
    s += bullets([
        f"Final model: outlier-robust, <b>drift-corrected LightGBM ensemble</b> on log(rate). Walk-forward validation on three "
        f"time folds gives <b>MAPE {fin_clean['MAPE%']:.2f}%</b> (median error {fin_clean['MedAPE%']:.2f}%, R-squared {fin_clean['R2']:.3f}) on plausible quotes, versus "
        f"8.42% for a naive rate-per-mile baseline. On the Sep–Oct fold, the closest rehearsal of the Nov–Dec task, MAPE is {fin_last['MAPE%']:.2f}%.",
        f"About 1.6% of training quotes are anomalous (≈$0.3 to $14 per mile). They dominate RMSE (≈{fin_all['RMSE']:.0f} on all rows regardless of model) "
        "but are unpredictable noise, so they are trimmed from training and reported separately in evaluation.",
        "Biggest lever found: a <b>slow upward drift in rate level</b> that the features do not explain and that a tree model cannot extrapolate. "
        "Estimating it with a low-capacity model and adding it back roughly halves the error on the last fold (3.44% → 1.65%).",
        "Because the target period is the future (Nov–Dec), <b>all validation is time-ordered</b>; a random split would have looked far better "
        "than reality because daily market features nearly identify a date.",
    ])

    s += [Paragraph("2. Data exploration and quality issues", H2)]
    s += [table([
        ["Finding", "Evidence", "Handling"],
        ["Sign-flipped weights", "0.61% of train (292) and 145 validation rows are negative; |weight| matches the normal range", "Use absolute value; keep a flag"],
        ["Weights capped", "2.5% of rows sit exactly at 47,500 lb in both train and validation", "Flag column; trees treat it as its own regime"],
        ["Missing values", "weight 0.62% (300), market_index 0.78% (374); similar rate in validation", "weight left as NaN (native LightGBM support); market_index imputed with that day's mean of other loads"],
        ["Anomalous quotes", "749 train rows (1.56%) with rate/mile far from norm, both tails (≈$0.33 to $14/mi vs typical $2.0–2.4); uniformly spread across months/equipment", "Trimmed from training via robust median/MAD rule per equipment (k=4). Evaluated separately as 'all' vs 'clean'"],
        ["Noisy distance", "Same route varies by ≈2% load to load (mean std 19 mi over 4,014 routes)", "Add stable route-median distance (computed label-free) as the main distance feature; keep raw ratio"],
        ["Unreliable coordinates", "City lat/lon do not match real geography (e.g. Baltimore at lon −72.7). distance ≈ 1.18 × haversine with a 70-mile floor", "Distance is the geographic signal; coordinates kept as weak categorical-like features"],
        ["No duplicates; clean IDs", "48,000 unique load_ids, no duplicate rows, all categories shared with validation", "None needed"],
        ["Strong, structured signal", "rate/mile falls smoothly with distance (≈$3.0 at 100 mi to ≈$1.9 at 3,000 mi); Reefer > Flatbed > Dry Van; quote_signal has a U-shaped effect; weekday pattern; market_index is a strong daily driver", "Modelled with trees on log rate; features engineered accordingly"],
    ], [1.2 * inch, 3.1 * inch, 2.6 * inch])]
    s += [Spacer(1, 6)]

    s += [Paragraph("3. Train / validation split", H2)]
    s += [Paragraph(
        "<b>train_test.csv</b> covers 1 Jan – 31 Oct 2025 and <b>validation.csv</b> covers 1 Nov – 31 Dec 2025 (no labels). The task is therefore pure "
        "forecasting. I used <b>expanding-window walk-forward validation</b>: train on all earlier data, test on the next two months. "
        "Folds: (Jan–Apr → May–Jun), (Jan–Jun → Jul–Aug), (Jan–Aug → Sep–Oct). No shuffling and no random K-fold, which would leak neighbouring-day "
        "information. All label-free preprocessing (daily market tables, route-median distances) uses features only; target-dependent steps "
        "(trimming thresholds, drift estimate, model fit) are fitted inside each fold on training rows only. After choosing the configuration, "
        "the final model is refit on all 48,000 labeled rows.", BODY), img("outputs/fig_split.png")]

    s += [PageBreak(), Paragraph("4. Model and results", H2)]
    s += [Paragraph(
        "<b>Features:</b> log route distance, equipment, weight (+ negative / capped / missing flags), market_index, quote_signal and its distance from the "
        "typical level, daily mean market signals and centered rolling means (known for all of Nov–Dec), day-of-week, origin, destination and route. "
        "Month and day-of-year are deliberately excluded: they cannot extrapolate to Nov–Dec.<br/>"
        "<b>Pipeline:</b> (1) trim anomalous training quotes; (2) estimate level drift with a spline-ridge model and a straight-line fit to its residuals over "
        "the last 120 days; (3) fit LightGBM (L2 and Huber objectives, 3 seeds each, geometric-mean blend) on the detrended log rate; (4) add the "
        "extrapolated drift back at prediction time.<br/>"
        "<b>Why LightGBM:</b> handles NaNs and mixed categorical/numeric features natively, captures the non-linear distance, quote_signal and "
        "market interactions, and trains in seconds. Ridge/splines were competitive on smooth structure and are reused for drift estimation.", BODY)]
    s += [table(res_rows, [2.55 * inch, 0.6 * inch, 0.8 * inch, 0.6 * inch, 0.65 * inch, 0.5 * inch, 1.0 * inch]),
          Paragraph("Mean over 3 time folds on plausible quotes (rate per mile between $1 and $5, ≈98% of rows). "
                    f"On <i>all</i> rows, including anomalous quotes, the final model has MAPE {fin_all['MAPE%']:.2f}%, median APE {fin_all['MedAPE%']:.2f}% and MAE ${fin_all['MAE']:.0f}.", SMALL),
          Spacer(1, 4), img("outputs/fig_cv.png", 6.2 * inch)]

    s += [Paragraph("5. Key finding: hidden drift in rate level", H2)]
    s += [Paragraph(
        "After controlling for every feature, the residual of a low-capacity model rises from about −3% in January to +2% in October, evenly across equipment types and "
        "distance bands. Flexible trees can absorb this in-sample because daily market features act almost like a date ID, yet cannot extrapolate it forward, "
        "which produced a persistent under-prediction on future folds. Removing the drift before fitting and extrapolating it afterwards (120-day window) "
        "cut Sep–Oct MAPE from 3.44% to 1.65%. I checked three damping settings; the undamped slope was best on average and is the simplest to explain. "
        "The estimated drift is only ≈0.6% per month, so it is a modest correction that matters because the remaining error is small.", BODY),
          img("outputs/fig_drift.png", 6.2 * inch), img("outputs/fig_holdout.png", 6.2 * inch),
          Paragraph("Holdout (train Jan–Aug, test Sep–Oct): predictions track actuals closely; a small conservative bias of roughly −1% to −2% remains.", SMALL)]

    s += [Paragraph("6. Fixed December prediction chart", H2)]
    s += [Paragraph(
        "The chart input is a single lane (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb) where only the date changes. The December rows carry no "
        "market_index or quote_signal, so the model receives the <b>daily market signal observed in validation.csv for each December date</b> "
        "(label-free, legitimately available) and the route's median distance; quote_signal is set to that day's average. City coordinates are filled from the training data. "
        f"Predicted rate ranges ${dec.predicted_rate.min():.0f}–${dec.predicted_rate.max():.0f} (≈${dec.predicted_rate.mean() / 360:.2f}/mile), consistent with the lane's history "
        "(≈$2.2–2.5/mile in Aug–Oct). The ±1% weekly cycle follows the weekday pattern in market_index and the small upward drift; the Christmas-week bump follows the "
        "market index. Differences are small because every other input is fixed.", BODY),
          img("scorer_results/candidate_december.png", 6.9 * inch)]

    s += [Paragraph("7. Limitations and next steps", H2)]
    s += bullets([
        "The drift is extrapolated linearly; if the true level plateaus or reverses in Nov–Dec, predictions will be slightly too high. Re-estimating it as soon as November labels arrive would be the first monitoring step.",
        "The anomalous ~1.6% of quotes cannot be predicted from the given features; if they are labelling errors a data fix upstream is better than modelling. If they are real (expedited, deadhead), a separate classifier and quantile/interval predictions would help.",
        "Residual under-prediction of ≈1–2% persists in time folds. Next experiments: per-lane level adjustment from recent loads, quantile objectives for pricing ranges, and a lane-level hierarchical model.",
        "In production: monitor daily bias and MAPE per equipment, retrain monthly with a rolling window, and alert on market_index regime breaks (a sharp break occurred in late July).",
    ])
    doc.build(s)
    print("wrote Freight_Rate_Report.pdf")


if __name__ == "__main__":
    main()
