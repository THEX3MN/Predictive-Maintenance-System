# ===========================================================
# evaluation.py
# Purpose: Deeper evaluation of the trained models (Objectives 5 and 7),
# run AFTER train_model.py.
#
#   0. Cross-validated comparison of the three models, ROC curves,
#      confusion matrices and Gradient Boosting feature importance
#   A. Feature ablation - does the model rely on mileage alone, or do
#      the live sensor readings add predictive value?
#   B. Time-based maintenance baseline (Objective 7) - how does a
#      fixed service-interval rule compare with the ML model on the
#      same hold-out vehicles?
#   C. Wear index (supervisor's mileage-index advice) - the 0-100 index
#      built from Mileage and KM Since Service (see wear_index.py):
#      flag rate per band, and how well the index alone separates
#      flagged from unflagged vehicles. NOT a model input.
#
# Produces:
#   results/model_cv.csv, results/feature_importance.csv
#   figures/fig_roc_curves.png, fig_confusion_matrices.png,
#   figures/fig_feature_importance.png
#   results/ablation_cv.csv
#   results/time_based_sweep.csv
#   results/ml_vs_rules.csv
#   figures/fig_ablation.png
#   figures/fig_time_based_sweep.png
#   figures/fig_ml_vs_rules.png
#   results/wear_index_bands.csv
#   results/wear_index_summary.csv
#   figures/fig_wear_index_bands.png
# ===========================================================

import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from preprocess import split_features_target

RANDOM_STATE = 42
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
C_NORMAL, C_MAINT, C_AMBER = "#0072B2", "#D55E00", "#E69F00"
INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})

df = pd.read_csv("vehicle_data_cleaned.csv")
X, y = split_features_target(df)

# Same split as train_model.py (same seed and stratification), so the
# hold-out vehicles are identical across every experiment.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


class WeightedGB(GradientBoostingClassifier):
    """Gradient Boosting that applies balanced sample weights inside fit(),
    so it can sit in a scikit-learn Pipeline and be cross-validated."""
    def fit(self, X_, y_, sample_weight=None):
        return super().fit(X_, y_,
                           sample_weight=compute_sample_weight("balanced", y_))


# =========================================================
# 0. CROSS-VALIDATED MODEL COMPARISON, ROC, CONFUSION MATRICES,
#    FEATURE IMPORTANCE (Objective 5 and research sub-question 1)
# =========================================================
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold as _SKF

MODEL_LABELS = {"logistic_regression": "Logistic Regression",
                "random_forest": "Random Forest",
                "gradient_boosting": "Gradient Boosting"}


def make_model(name):
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight="balanced")
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=42,
                                      class_weight="balanced")
    return WeightedGB(n_estimators=100, random_state=42)


cv5 = _SKF(n_splits=5, shuffle=True, random_state=42)
cv_rows = {}
for name, label in MODEL_LABELS.items():
    r = cross_validate(make_pipeline(StandardScaler(), make_model(name)),
                       X, y, cv=cv5,
                       scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
    cv_rows[label] = {f"{m}_{s}": getattr(r[f"test_{m}"], s)()
                      for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]
                      for s in ("mean", "std")}
cv_df = pd.DataFrame(cv_rows).T
cv_df.round(4).to_csv("results/model_cv.csv")
print("5-FOLD CROSS-VALIDATION (positive class = maintenance)\n", cv_df.round(3))

# Hold-out ROC curves and confusion matrices from the models saved by train_model.py
_scaler = joblib.load("models/scaler.pkl")
_Xs_test = _scaler.transform(X_test)
fig, ax = plt.subplots(figsize=(5.6, 5))
fig_cm, axes_cm = plt.subplots(1, 3, figsize=(11, 3.6))
for (name, label), colour, ax_cm in zip(MODEL_LABELS.items(),
                                        [C_NORMAL, C_AMBER, C_MAINT], axes_cm):
    mdl = joblib.load(f"models/{name}.pkl")
    proba = mdl.predict_proba(_Xs_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, color=colour, linewidth=2,
            label=f"{label} (AUC {roc_auc_score(y_test, proba):.3f})")
    cm = confusion_matrix(y_test, mdl.predict(_Xs_test))
    ax_cm.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax_cm.text(j, i, f"{v:,}", ha="center", va="center",
                   color="white" if v > cm.max() / 2 else INK, fontsize=12)
    ax_cm.set_xticks([0, 1], ["Normal", "Maintenance"])
    ax_cm.set_yticks([0, 1], ["Normal", "Maintenance"])
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    ax_cm.set_title(label)
    ax_cm.grid(False)
ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves (hold-out test set)")
ax.legend(loc="lower right")
fig.savefig("figures/fig_roc_curves.png")
fig_cm.tight_layout()
fig_cm.savefig("figures/fig_confusion_matrices.png")
plt.close("all")

# Feature importance of the dashboard model (Gradient Boosting)
gb = joblib.load("models/gradient_boosting.pkl")
imp = pd.Series(gb.feature_importances_, index=X.columns).sort_values()
imp.round(4).sort_values(ascending=False).to_csv(
    "results/feature_importance.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.barh(imp.index, imp.values, color=C_MAINT)
ax.set_xlabel("Importance (share of total)")
ax.set_title("Gradient Boosting feature importance")
ax.grid(axis="y", visible=False)
fig.savefig("figures/fig_feature_importance.png")
plt.close(fig)
print("\nTop features:\n", imp.sort_values(ascending=False).head(6).round(3))

# =========================================================
# A. FEATURE ABLATION (5-fold stratified CV, Gradient Boosting)
# =========================================================
USAGE = ["Mileage", "KM Since Service"]
feature_sets = {
    "All 14 features": list(X.columns),
    "Without Mileage": [c for c in X.columns if c != "Mileage"],
    "Sensors only (no Mileage, no KM Since Service)":
        [c for c in X.columns if c not in USAGE],
    "Usage only (Mileage + KM Since Service)": USAGE,
    "Mileage only": ["Mileage"],
}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

rows = {}
for label, cols in feature_sets.items():
    pipe = make_pipeline(StandardScaler(),
                         WeightedGB(n_estimators=100, random_state=RANDOM_STATE))
    cv = cross_validate(pipe, X[cols], y, cv=skf, scoring=scoring)
    rows[label] = {"n_features": len(cols)}
    for m in scoring:
        rows[label][f"{m}_mean"] = cv[f"test_{m}"].mean()
        rows[label][f"{m}_std"] = cv[f"test_{m}"].std()
    print(f"{label:48s} F1={rows[label]['f1_mean']:.3f} "
          f"AUC={rows[label]['roc_auc_mean']:.3f} "
          f"recall={rows[label]['recall_mean']:.3f}")
abl = pd.DataFrame(rows).T
abl.round(4).to_csv("results/ablation_cv.csv")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharey=True)
short = ["All 14 features", "Without Mileage", "Sensors only\n(no usage data)",
         "Usage only\n(Mileage + KM Since Service)", "Mileage only"]
ypos = np.arange(len(short))[::-1]
for ax, metric, title in zip(axes, ["f1", "roc_auc"],
                             ["F1 score (maintenance class)", "ROC-AUC"]):
    m, s = abl[f"{metric}_mean"].values, abl[f"{metric}_std"].values
    ax.barh(ypos, m, xerr=s, height=0.6, color=C_MAINT,
            error_kw=dict(ecolor=INK, capsize=3, lw=1))
    for yy, mm in zip(ypos, m):
        ax.text(0.02, yy, f"{mm:.3f}", va="center", color="white",
                fontweight="bold", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ypos, short)
fig.suptitle("Feature ablation: Gradient Boosting, 5-fold cross-validation "
             "(bars = mean, whiskers = std)", y=1.03, fontweight="bold")
fig.tight_layout()
fig.savefig("figures/fig_ablation.png")
plt.close(fig)

# =========================================================
# B. TIME-BASED MAINTENANCE BASELINE (Objective 7)
# =========================================================
# A time/distance-based schedule flags a vehicle as "due for maintenance"
# when it has covered at least X km since its last service. That is the
# conventional alternative to predictive maintenance. Two variants are
# tested: a service-interval rule (KM Since Service >= X) and an
# age-based rule (Mileage >= X), the latter being the strongest
# non-ML schedule the data allows.
def score(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred),
            "f1": f1_score(y_true, pred)}


sweep_rows = []
grids = {"KM Since Service": np.arange(1000, 30001, 500),
         "Mileage": np.arange(10000, 250001, 2500)}
for col, grid in grids.items():
    for x in grid:
        s = score(y_train, (X_train[col] >= x).astype(int))
        sweep_rows.append({"rule_feature": col, "threshold": x, **s})
sweep = pd.DataFrame(sweep_rows)
sweep.round(4).to_csv("results/time_based_sweep.csv", index=False)

# Threshold choice: the F1-optimal threshold on the TRAINING set, then
# scored once on the hold-out set (so the rule is not tuned on test data).
best = {}
for col in grids:
    sub = sweep[sweep.rule_feature == col]
    best[col] = int(sub.loc[sub["f1"].idxmax(), "threshold"])
print("\nBest training thresholds:", best)

comparison = {}
for km in (5000, 10000, 15000):
    comparison[f"Service every {km:,} km"] = score(
        y_test, (X_test["KM Since Service"] >= km).astype(int))
# Reference row: flagging every vehicle. The F1-optimal service interval on
# the training set collapses to this (1,000 km), i.e. a service-interval
# rule cannot beat "service everything" on F1 - it is not a useful rule.
comparison["Flag every vehicle (reference)"] = score(
    y_test, np.ones(len(y_test), dtype=int))
comparison[f"Mileage rule, tuned ({best['Mileage']:,} km)"] = score(
    y_test, (X_test["Mileage"] >= best["Mileage"]).astype(int))

# ML models (trained by train_model.py on the same split)
scaler = joblib.load("models/scaler.pkl")
Xs_test = scaler.transform(X_test)
for name, label in [("logistic_regression", "Logistic Regression"),
                    ("random_forest", "Random Forest"),
                    ("gradient_boosting", "Gradient Boosting")]:
    model = joblib.load(f"models/{name}.pkl")
    comparison[f"ML: {label}"] = score(y_test, model.predict(Xs_test))

# Same model without Mileage, to show the sensor-only predictive value
cols_nm = [c for c in X.columns if c != "Mileage"]
pipe_nm = make_pipeline(StandardScaler(),
                        WeightedGB(n_estimators=100, random_state=RANDOM_STATE))
pipe_nm.fit(X_train[cols_nm], y_train)
comparison["ML: Gradient Boosting (no Mileage)"] = score(
    y_test, pipe_nm.predict(X_test[cols_nm]))

cmp_df = pd.DataFrame(comparison).T
cmp_df.round(4).to_csv("results/ml_vs_rules.csv")
pd.set_option("display.width", 250)
print("\nML VS TIME-BASED RULES (hold-out test set, n=%d)\n" % len(y_test),
      cmp_df.round(3))

# ---- Figure: threshold sweep for the service-interval rule ----
sub = sweep[sweep.rule_feature == "KM Since Service"]
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for metric, colour, label in [("recall", C_MAINT, "Recall"),
                              ("precision", C_NORMAL, "Precision"),
                              ("f1", INK, "F1")]:
    ax.plot(sub["threshold"], sub[metric], color=colour, linewidth=2, label=label)
for km in (5000, 10000, 15000):
    ax.axvline(km, color=MUTED, linestyle=":", linewidth=1)
    ax.text(km + 200, 1.02, f"{km // 1000}k km", color=MUTED, fontsize=8.5)
ax.set_xlabel("Service interval X (km since last service)")
ax.set_ylabel("Score (training set)")
ax.set_ylim(0, 1.1)
ax.set_title("Service-interval rule: recall and precision trade off")
ax.legend(loc="center right")
fig.savefig("figures/fig_time_based_sweep.png")
plt.close(fig)

# ---- Figure: ML vs rules (F1, recall, precision) ----
order = list(cmp_df.index)
fig, ax = plt.subplots(figsize=(9.6, 5.2))
h = 0.26
ypos = np.arange(len(order))[::-1]
for k, (metric, colour, label) in enumerate([("precision", C_NORMAL, "Precision"),
                                             ("recall", C_MAINT, "Recall"),
                                             ("f1", INK, "F1")]):
    ax.barh(ypos + (1 - k) * h, cmp_df[metric].values, height=h * 0.92,
            color=colour, label=label)
    for yy, v in zip(ypos + (1 - k) * h, cmp_df[metric].values):
        ax.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=7.5, color=INK)
ax.set_yticks(ypos, order)
ax.set_xlim(0, 1.1)
ax.set_xlabel("Score on hold-out test set (n = 4,000 vehicles)")
ax.set_title("Predictive models vs time-based maintenance rules")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper right")      # top rows are short, so this corner is empty
fig.savefig("figures/fig_ml_vs_rules.png")
plt.close(fig)


# =========================================================
# C. WEAR INDEX (supervisor's mileage-index advice)
# =========================================================
# The wear index (see wear_index.py) summarises Mileage and KM Since
# Service as one 0-100 number, using percentile ranks fitted on the
# TRAINING vehicles only. It is NOT a model input, so nothing above
# changes. Here it is checked against the real flags on the hold-out
# vehicles:
#   1. the flag rate in each band (does a higher band mean a larger share
#      of vehicles flagged for maintenance?)
#   2. how well the index alone separates flagged from unflagged vehicles
#      (ROC-AUC), for the equal-weight index, a 75/25 weighting and each
#      reading on its own
from wear_index import (BAND_EDGES, BAND_NAMES, WEAR_COLUMNS,
                        fit_wear_reference, wear_bands, wear_index)

wear_ref = fit_wear_reference(X_train)
idx_test = wear_index(X_test, wear_ref)
y_test_arr = y_test.to_numpy()
band_test = np.array(wear_bands(idx_test))

lows = [0.0] + list(BAND_EDGES)
highs = list(BAND_EDGES) + [100.0]
band_rows = []
for band, lo, hi in zip(BAND_NAMES, lows, highs):
    in_band = band_test == band
    n = int(in_band.sum())
    flagged = int(y_test_arr[in_band].sum())
    band_rows.append({"band": band, "index_from": lo, "index_to": hi,
                      "vehicles": n,
                      "share_of_vehicles_pct": 100 * n / len(y_test_arr),
                      "flagged": flagged,
                      "flag_rate_pct": 100 * flagged / n if n else float("nan")})
band_df = pd.DataFrame(band_rows).set_index("band")
band_df.round(2).to_csv("results/wear_index_bands.csv")
print("\nWEAR INDEX BANDS (hold-out test set, n=%d)\n" % len(y_test_arr),
      band_df.round(1))


def best_index_threshold(scores, labels):
    """Index value (1-99) that gives the best F1 on the TRAINING vehicles."""
    grid = np.arange(1, 100)
    f1s = [f1_score(labels, (scores >= t).astype(int)) for t in grid]
    return int(grid[int(np.argmax(f1s))])


variants = {
    "Wear index (50% Mileage, 50% KM Since Service)":
        {"Mileage": 0.5, "KM Since Service": 0.5},
    "Wear index (75% Mileage, 25% KM Since Service)":
        {"Mileage": 0.75, "KM Since Service": 0.25},
    "Mileage percentile only": {"Mileage": 1.0, "KM Since Service": 0.0},
    "KM Since Service percentile only": {"Mileage": 0.0, "KM Since Service": 1.0},
}
summary_rows = {}
for label, weights in variants.items():
    tr = wear_index(X_train, wear_ref, weights)
    te = wear_index(X_test, wear_ref, weights)
    cut = best_index_threshold(tr, y_train)         # chosen on training data only
    pred = (te >= cut).astype(int)
    summary_rows[label] = {"roc_auc_test": roc_auc_score(y_test, te),
                           "threshold_from_training": cut,
                           "precision": precision_score(y_test, pred, zero_division=0),
                           "recall": recall_score(y_test, pred),
                           "f1": f1_score(y_test, pred)}
summary_df = pd.DataFrame(summary_rows).T
summary_df.round(4).to_csv("results/wear_index_summary.csv")
print("\nWEAR INDEX ON ITS OWN (hold-out test set)\n", summary_df.round(3))

# ---- Figure: flag rate in each wear band ----
band_colours = [C_NORMAL, C_AMBER, C_MAINT, INK]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
bars = ax.bar(band_df.index, band_df["flag_rate_pct"], color=band_colours)
for bar, (_, r) in zip(bars, band_df.iterrows()):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
            f"{r['flag_rate_pct']:.1f}%\n(n = {int(r['vehicles']):,})",
            ha="center", va="bottom", fontsize=9, color=INK)
ax.set_ylim(0, 112)
ax.set_ylabel("Vehicles flagged for maintenance (%)")
ax.set_xlabel("Wear band (index 0-25 / 25-50 / 50-75 / 75-100)")
ax.set_title("Flag rate rises with the wear index (hold-out test set)")
ax.grid(axis="x", visible=False)
fig.savefig("figures/fig_wear_index_bands.png")
plt.close(fig)
