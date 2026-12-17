# ===========================================================
# train_model.py
# Purpose: Train and compare three classification models on the
# cleaned vehicle dataset, then save the trained models and
# supporting artefacts for use by the Streamlit dashboard (app.py).
#
# Run this after preprocess.py and before evaluation.py and app.py
# (pipeline step 5 of 7).
#
# Target  : "Maintenance Flag" (0 = no maintenance, 1 = maintenance)
# Features: the 14 numeric operational parameters. "Engine Condition"
#           is excluded because the target is derived from it
#           (target leakage - see preprocess.py).
#
# Produces:
#   - models/logistic_regression.pkl
#   - models/random_forest.pkl
#   - models/gradient_boosting.pkl
#   - models/scaler.pkl              (fitted StandardScaler)
#   - models/feature_columns.pkl     (exact feature order used in training)
#   - models/feature_ranges.pkl      (min/max of each feature in the
#                                     training data, used by the dashboard
#                                     to warn about out-of-range inputs)
#   - models/reference_stats.pkl     (what a healthy vehicle looks like,
#                                     used by the dashboard's gauges,
#                                     charts and demo presets; also holds
#                                     the training-data reference for the
#                                     wear index, see wear_index.py)
#   - models/model_comparison.csv    (accuracy/precision/recall/F1 table)
# ===========================================================

import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

from preprocess import split_features_target
from wear_index import fit_wear_reference, wear_index, wear_bands, BAND_NAMES

# Create the output folder if it does not exist yet
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------
# 1. Load the cleaned dataset and separate features / target
# ---------------------------------------------------------
df = pd.read_csv("vehicle_data_cleaned.csv")

# Drops "Maintenance Flag" (the target) and "Engine Condition" (leakage)
X, y = split_features_target(df)

print("Features used:", X.columns.tolist())
print("Target distribution:\n", y.value_counts())

# ---------------------------------------------------------
# 2. Train/test split
# ---------------------------------------------------------
# stratify=y keeps the 70%/30% class balance identical in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 3. Scale features
# ---------------------------------------------------------
# Scaling prevents features with large ranges (e.g. Mileage, which spans
# hundreds of thousands) from dominating features with small ranges
# (e.g. pressures, which span single digits). This matters most for
# Logistic Regression; Random Forest and Gradient Boosting are not
# sensitive to feature scale, but scaling them too keeps preprocessing
# consistent across all three models.
# The scaler is fitted on the TRAINING data only, then applied to the
# test data, so no test information leaks into training.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Define models to train and compare
# ---------------------------------------------------------
# class_weight='balanced' is applied to Logistic Regression and Random
# Forest to reduce bias toward the majority class (Normal, 70% of the
# data). GradientBoostingClassifier has no class_weight parameter, but
# its fit() method accepts per-sample weights, so the same balancing is
# applied to it through sample_weight in the training loop below. All
# three models are therefore trained under the same class balancing.
models = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    "gradient_boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# ---------------------------------------------------------
# 5. Train, evaluate, and save each model
# ---------------------------------------------------------
results = {}

for name, model in models.items():
    if name == "gradient_boosting":
        # Equivalent of class_weight='balanced': each sample is weighted
        # inversely to the frequency of its class
        model.fit(X_train_scaled, y_train,
                  sample_weight=compute_sample_weight("balanced", y_train))
    else:
        model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    # Precision, recall and F1 are reported for the MAINTENANCE class
    # (class 1) only. A weighted average over both classes is dominated by
    # the Normal class (70% of the data) and hides how well the model
    # finds vehicles that genuinely need maintenance. Recall for class 1 is
    # the most important figure here: a low value means faulty vehicles
    # are being missed. The weighted F1 is kept as an extra column so the
    # results can still be compared with the interim report's table.
    results[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, pos_label=1),
        "recall": recall_score(y_test, preds, pos_label=1),
        "f1": f1_score(y_test, preds, pos_label=1),
        "f1_weighted": f1_score(y_test, preds, average='weighted')
    }

    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")
    for metric, value in results[name].items():
        print(f"  {metric}: {value:.3f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, preds))

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    # Save each trained model separately so any one of them can be
    # loaded independently by the dashboard without retraining
    joblib.dump(model, f"models/{name}.pkl")

# Save the fitted scaler - the dashboard must use this exact scaler
# (not a new one) so that live input is scaled the same way as training data
joblib.dump(scaler, "models/scaler.pkl")

# Save the exact feature column order used during training - the dashboard
# must build its input DataFrame in this same order, or predictions will
# be silently wrong (scikit-learn does not check column names, only order)
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

# Save the range (min, max) of every feature in the training data. The
# models have never seen values outside these ranges, so predictions for
# such inputs are extrapolations and cannot be trusted. The dashboard uses
# this file to warn the user when an entered value falls outside the range.
feature_ranges = {
    col: (float(X_train[col].min()), float(X_train[col].max()))
    for col in X_train.columns
}
joblib.dump(feature_ranges, "models/feature_ranges.pkl")

# Save reference statistics describing what a HEALTHY vehicle looks like
# in the training data. The dashboard uses them to draw the gauge colour
# bands, the "how unusual is this reading" chart and the component status
# tiles. They are descriptive summaries of the data, not model outputs.
#   normal_mean / normal_std : mean and spread of each feature for healthy
#                              vehicles (Maintenance Flag = 0)
#   normal_q                 : 1st, 10th, 90th and 99th percentiles for
#                              healthy vehicles (gauge band limits)
#   direction                : +1 if the feature is HIGHER in vehicles that
#                              need maintenance, -1 if it is LOWER
#   indicator_features       : features with a clear link to the flag
#                              (|correlation| >= 0.10); the others, such as
#                              RPM or speed, describe how the vehicle is
#                              being driven, not its health
#   preset_values            : median reading per Engine Condition class,
#                              used for the dashboard's demo buttons.
#                              "Engine Condition" is used ONLY here, never
#                              as a model input.
#   wear_reference           : the sorted training values of Mileage and
#                              KM Since Service, from which the dashboard
#                              works out the wear index (see wear_index.py).
#                              Fitted on the training data only; the wear
#                              index is NOT a model input.
healthy = X_train[y_train == 0]
unhealthy = X_train[y_train == 1]
correlation = X_train.corrwith(y_train)
condition_train = df.loc[X_train.index, "Engine Condition"]

reference_stats = {
    "normal_mean": healthy.mean().to_dict(),
    "normal_std": healthy.std().to_dict(),
    "normal_q": {q: healthy.quantile(q).to_dict() for q in (0.01, 0.10, 0.90, 0.99)},
    "direction": {
        col: (1 if unhealthy[col].mean() > healthy[col].mean() else -1)
        for col in X_train.columns
    },
    "indicator_features": [
        col for col in X_train.columns if abs(correlation[col]) >= 0.10
    ],
    "preset_values": {
        condition: X_train[condition_train == condition].median().to_dict()
        for condition in ("Normal", "Warning", "Critical")
    },
    "wear_reference": fit_wear_reference(X_train),
}
joblib.dump(reference_stats, "models/reference_stats.pkl")

# Quick check of the wear index on the training vehicles: how many fall
# in each band, and what share of each band was flagged for maintenance
train_bands = pd.Series(
    wear_bands(wear_index(X_train, reference_stats["wear_reference"])),
    index=X_train.index)
print(f"\n{'='*50}")
print("WEAR INDEX BANDS (training vehicles)")
print(f"{'='*50}")
for band in BAND_NAMES:
    in_band = train_bands == band
    print(f"  {band:10s} vehicles: {int(in_band.sum()):5d}   "
          f"flagged for maintenance: {y_train[in_band].mean() * 100:5.1f}%")

# ---------------------------------------------------------
# 6. Print a clean comparison table at the end
# ---------------------------------------------------------
print(f"\n{'='*50}")
print("MODEL COMPARISON SUMMARY")
print("(precision, recall and f1 refer to the Maintenance class)")
print(f"{'='*50}")
results_df = pd.DataFrame(results).T
print(results_df)

# Save the comparison table - this is the source of the model comparison
# table in the report
results_df.to_csv("models/model_comparison.csv")
print("\nComparison table saved to models/model_comparison.csv")
