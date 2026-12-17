# ===========================================================
# wear_index.py
# Purpose: Define the WEAR INDEX, a single 0-100 summary of how much
# use a vehicle has seen, built from the two usage readings
# (Mileage and KM Since Service).
#
# This is a helper module (like preprocess.py): it is imported by
# train_model.py, evaluation.py and app.py and is NOT run directly.
#
# How the index is calculated:
#   1. For each usage reading, find its PERCENTILE RANK among the
#      vehicles in the TRAINING data (0 = lower than every training
#      vehicle, 100 = higher than every training vehicle). The
#      reference values are fitted on the training data only, so no
#      test information is used.
#   2. Take the weighted average of the two percentile ranks (75% Mileage, 25% KM Since Service,
#      chosen by 5-fold CV on training data). The result is the wear index, 0 to 100.
#   3. Place the index in one of four bands:
#          Low        0 to under 25
#          Moderate  25 to under 50
#          High      50 to under 75
#          Very high 75 to 100
#
# IMPORTANT: the wear index is a descriptive summary shown on the
# dashboard and analysed in evaluation.py. It is NOT an input to any
# of the three models, so the model results are not affected by it.
# ===========================================================

import numpy as np

# The two readings the index is built from, and their weights
WEAR_COLUMNS = ["Mileage", "KM Since Service"]
WEAR_WEIGHTS = {"Mileage": 0.75, "KM Since Service": 0.25}

# Band boundaries (on the 0-100 index) and band names
BAND_EDGES = [25.0, 50.0, 75.0]
BAND_NAMES = ["Low", "Moderate", "High", "Very high"]


def fit_wear_reference(X_train):
    """Store the sorted training values of each usage reading.
    This is the only thing 'learned' by the wear index, and it is
    learned from the training data alone."""
    return {col: np.sort(X_train[col].to_numpy(dtype=float)) for col in WEAR_COLUMNS}


def percentile_rank(values, sorted_reference):
    """Percentage (0-100) of training vehicles that a value exceeds.
    Ties are counted as half, so a value equal to many training values
    lands in the middle of that group rather than at one end."""
    values = np.asarray(values, dtype=float)
    n = len(sorted_reference)
    below = np.searchsorted(sorted_reference, values, side="left")
    up_to = np.searchsorted(sorted_reference, values, side="right")
    return 100.0 * (below + up_to) / (2.0 * n)


def wear_index(data, reference, weights=None):
    """Wear index (0-100) for one vehicle or many.
    data      : a dict, Series or DataFrame holding the usage readings
    reference : the output of fit_wear_reference()
    weights   : optional {column: weight}; defaults to equal weights"""
    weights = weights or WEAR_WEIGHTS
    total = sum(weights[col] for col in WEAR_COLUMNS)
    score = sum(weights[col] * percentile_rank(data[col], reference[col])
                for col in WEAR_COLUMNS)
    return score / total


def wear_band(index):
    """Band name for one index value, e.g. 62.4 -> 'High'."""
    return BAND_NAMES[int(np.searchsorted(BAND_EDGES, index, side="right"))]


def wear_bands(indices):
    """Band names for an array of index values."""
    positions = np.searchsorted(BAND_EDGES, np.asarray(indices), side="right")
    return [BAND_NAMES[p] for p in positions]
