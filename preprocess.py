# ===========================================================
# preprocess.py
# Purpose: Clean the raw vehicle dataset and save a processed
# copy ready for model training.
# Run this after explore.py and before check_class_means.py, eda.py and
# train_model.py (pipeline step 2 of 7).
#
# Steps performed:
#   1. Remove exact duplicate rows
#   2. Fill missing numeric values with the column median
#   3. Save the cleaned dataset to a new CSV file
#
# Both label columns are kept in the cleaned file. The separation of
# features from the target (and removal of the leaking label column)
# happens in split_features_target(), which train_model.py applies.
# ===========================================================

import pandas as pd

# Target the model predicts, and the label column that must be excluded
# from the inputs. Engine Condition (Normal/Warning/Critical) is the
# source from which Maintenance Flag was derived, so keeping it as an
# input would hand the model the answer (target leakage).
TARGET_COL = "Maintenance Flag"
LEAKAGE_COLS = ["Engine Condition"]


def load_and_clean(path):
    """
    Load a raw CSV file and apply basic cleaning:
    - Drops exact duplicate rows
    - Fills missing numeric values using the column median

    Median imputation was chosen over mean imputation because it is
    less sensitive to outliers, and over dropping rows because the
    dataset size did not require discarding data unnecessarily.
    """
    df = pd.read_csv(path)

    # Drop exact duplicate rows (same values across all columns)
    df = df.drop_duplicates()

    # Handle missing values - median fill for numeric columns only.
    # select_dtypes("number") covers both int and float columns.
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df


def split_features_target(df, target_col=TARGET_COL, drop_cols=LEAKAGE_COLS):
    """
    Split a DataFrame into features (X) and target label (y).

    target_col: exact column name of the label to predict
                (default "Maintenance Flag" - note the space).
    drop_cols : other label columns to exclude from the features so
                the target cannot leak into the inputs.
    """
    X = df.drop(columns=[target_col] + list(drop_cols))
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    # Load and clean the raw dataset
    df = load_and_clean("vehicle_dataset.csv")

    # Save the cleaned dataset - this is the file train_model.py reads from
    df.to_csv("vehicle_data_cleaned.csv", index=False)
    print("Saved cleaned data:", df.shape)

    # Quick confirmation that the split works correctly before moving on
    # to model training (verification only - the actual split used for
    # training happens again in train_model.py)
    X, y = split_features_target(df)
    print("Features (X):", X.columns.tolist())
    print("Target (y) distribution:\n", y.value_counts())
