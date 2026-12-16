"""Fit leakage-controlled spline logistic margins for the LightGBM offset."""

import numpy as np
from joblib import dump
from sklearn.model_selection import StratifiedKFold

from compare_pipelines import SEED, additive_model


def spline_offsets(x_fit, y_fit, x_hold, x_test, model_path=None):
    """Return cross-fitted training margins and outer-model holdout and test margins."""
    labels = np.asarray(y_fit)
    train_margin = np.empty(len(x_fit), dtype=np.float64)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    for fit, hold in inner.split(x_fit, labels):
        x_inner = x_fit.iloc[fit]
        model = additive_model(x_inner).fit(x_inner, labels[fit])
        train_margin[hold] = model.decision_function(x_fit.iloc[hold])

    outer_model = additive_model(x_fit).fit(x_fit, labels)
    hold_margin = outer_model.decision_function(x_hold)
    test_margin = None if x_test is None else outer_model.decision_function(x_test)
    if model_path is not None:
        dump(outer_model, model_path)
    return train_margin, hold_margin, test_margin
