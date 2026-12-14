"""Align GenTF token likelihood ratios and fit a held-out L2 calibrator."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def canonical_slot_llr(positive_logp, negative_logp, slot_ids):
    """Scatter per-token log probabilities from sequence order into canonical slots.

    Both log-probability tensors are rows by slots. Each row of slot_ids must
    be a permutation of the canonical slot indices. A shared 1-D order works
    for a fixed-order model. Average the returned matrices over orders.
    """
    if positive_logp.ndim != 2 or positive_logp.shape != negative_logp.shape:
        raise ValueError("Expected two equally shaped row-by-slot log-probability tensors.")
    if slot_ids.shape not in (positive_logp.shape, positive_logp.shape[1:]):
        raise ValueError("Expected a shared slot order or one slot order per row.")
    likelihood_ratio = positive_logp.float() - negative_logp.float()
    return likelihood_ratio.new_zeros(likelihood_ratio.shape).scatter_(
        1, slot_ids.expand_as(likelihood_ratio), likelihood_ratio,
    )


def fit_field_llr(features, labels, *, base_fit_ids, calibration_ids, evaluation_ids, c=1.0):
    """Fit a standardized L2 logistic model on disjoint calibration rows.

    The calibration features and future evaluation features must be scored
    by the same GenTF model trained solely on base_fit_ids. Supply features
    in calibration_ids order and use decision_function for evaluation logits.
    """
    groups = [np.asarray(ids) for ids in (base_fit_ids, calibration_ids, evaluation_ids)]
    if any(ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu" for ids in groups):
        raise ValueError("Base-fit, calibration and evaluation IDs must be nonempty integer vectors.")
    all_ids = np.concatenate(groups)
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError("Base-fit, calibration and evaluation IDs must be unique and disjoint.")

    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels)
    rows = len(groups[1])
    if features.ndim != 2 or features.shape[0] != rows or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError("Expected finite row-by-feature values for every calibration ID.")
    if labels.shape != (rows,) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected both binary labels across the calibration rows.")
    if not np.isfinite(c) or c <= 0:
        raise ValueError("The L2 logistic C must be positive and finite.")
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="lbfgs", max_iter=200)).fit(features, labels)
