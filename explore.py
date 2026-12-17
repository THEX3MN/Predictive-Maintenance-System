# ===========================================================
# explore.py
# Purpose: First-look inspection of the raw vehicle dataset.
# Run this FIRST, before preprocess.py (pipeline step 1 of 7).
#
# Dataset: vehicle_dataset.csv (20,000 rows, 16 columns)
#   - 14 numeric OBD-II style input features
#   - "Engine Condition"  : three-class label (Normal / Warning / Critical)
#   - "Maintenance Flag"  : binary label (0 = no maintenance, 1 = maintenance)
#
# This script only prints information; it does not modify any file.
# ===========================================================

import pandas as pd

DATA_PATH = "vehicle_dataset.csv"

df = pd.read_csv(DATA_PATH)

# --- Structure of the dataset ---
print("Shape (rows, columns):", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst five rows:")
print(df.head())

# --- Data types and completeness ---
print("\nColumn types and non-null counts:")
df.info()
print("\nMissing values per column:")
print(df.isnull().sum())
print("\nExact duplicate rows:", df.duplicated().sum())

# --- Summary statistics for the numeric columns ---
print("\nSummary statistics:")
print(df.describe().T)

# --- Label distributions ---
# Engine Condition is the detailed label; Maintenance Flag is the
# binary label used as the prediction target in train_model.py.
print("\nEngine Condition distribution:")
print(df["Engine Condition"].value_counts())
print("\nMaintenance Flag distribution:")
print(df["Maintenance Flag"].value_counts())

# Maintenance Flag is derived directly from Engine Condition
# (Normal -> 0, Warning/Critical -> 1). This cross-tabulation confirms
# that relationship, which is why Engine Condition must NOT be used as
# an input feature when predicting Maintenance Flag (target leakage).
print("\nEngine Condition vs Maintenance Flag:")
print(pd.crosstab(df["Engine Condition"], df["Maintenance Flag"]))
