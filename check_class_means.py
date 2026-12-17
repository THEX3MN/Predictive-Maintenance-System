# ===========================================================
# check_class_means.py
# Purpose: Diagnostic script comparing the average value of each
# operational feature between the classes of the target label.
#
# If a feature's average differs clearly between the classes, it carries
# useful signal for the models; if it barely differs, it contributes
# little. The output also shows whether the differences point in a
# physically sensible direction (e.g. lower oil pressure and higher
# temperatures in the maintenance class).
#
# Run after preprocess.py. Output feeds the "Feature means by class"
# table in the project report.
# ===========================================================

import pandas as pd

# Load the cleaned dataset (produced by preprocess.py)
df = pd.read_csv("vehicle_data_cleaned.csv")

# The 14 numeric input features. Both label columns are excluded.
feature_cols = [c for c in df.columns
                if c not in ("Engine Condition", "Maintenance Flag")]

# .T (transpose) flips each table so features are rows and classes are
# columns, which matches the layout used in the report.

# Binary view - the target the models are trained on (0 = Normal, 1 = Maintenance)
print("Feature means by Maintenance Flag (0 = Normal, 1 = Maintenance):")
print(df.groupby("Maintenance Flag")[feature_cols].mean().T.round(2))

# Three-class view - shows how the Warning class sits between Normal and Critical
print("\nFeature means by Engine Condition (Normal / Warning / Critical):")
print(df.groupby("Engine Condition")[feature_cols].mean()
        .T[["Normal", "Warning", "Critical"]].round(2))
