"""Build fold-local decision references from the archived raw S6E12 members."""

from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata

from experiment import ROOT, RUNS, file_hash, read_predictions, reference_paths


def default_members(seed):
    gentf = RUNS / f"gentf_bag_seed{seed}/gentf"
    lightgbm = RUNS / ("lgb_spline_leaves4_extended" if seed == 42 else "lgb_spline_leaves4_seed7")
    catboost = (ROOT / "artifacts/overnight/2026-12-10/catboost/catboost" if seed == 42
                else RUNS / "catboost_depth7_seed7")
    realmlp = RUNS / f"realmlp_token_seed{seed}"
    return [
        dict(name="gentf", oof=gentf / "oof.npz", test=gentf / "test.npz"),
        dict(name="lightgbm", oof=lightgbm / "oof.npz", test=lightgbm / "test.npz"),
        dict(name="catboost", oof=catboost / "depth7_oof.csv", test=catboost / "depth7_test.csv"),
        dict(name="realmlp", oof=realmlp / "oof.npz", test=realmlp / "test.npz"),
    ]


def normal(values):
    return ndtri((rankdata(values) - 0.5) / len(values))


def components(inputs, seed):
    members = default_members(seed)
    predictions = [read_predictions(Path(m["oof"]), inputs.ids, y=inputs.y, folds=inputs.folds)
                   for m in members[1:]]
    return predictions


def fixed_mix(gentf, base, folds):
    result = np.empty(len(gentf))
    for fold in np.unique(folds):
        hold = folds == fold
        lightgbm, catboost, realmlp = (part[hold] for part in base)
        tree_blend = 0.75 * lightgbm + 0.25 * catboost
        base_score = 0.75 * normal(tree_blend) + 0.25 * normal(realmlp)
        result[hold] = 0.60 * normal(gentf[hold]) + 0.40 * normal(base_score)
    return ndtr(result)



def clean_references(inputs, seed):
    members = default_members(seed)
    gen_path = Path(members[0]["oof"])
    gen = read_predictions(gen_path, inputs.ids, y=inputs.y, folds=inputs.folds, key="log_odds")
    fixed = fixed_mix(gen, components(inputs, seed), inputs.folds)
    reverse_path = reference_paths(seed)[1]
    reverse = read_predictions(reverse_path, inputs.ids, y=inputs.y, folds=inputs.folds,
                               key="fixed_order_log_odds")
    backup = np.empty_like(fixed)
    for fold in np.unique(inputs.folds):
        hold = inputs.folds == fold
        backup[hold] = ndtr(0.90 * normal(fixed[hold]) + 0.10 * normal(reverse[hold]))
    paths = [Path(member["oof"]) for member in members] + [reverse_path]
    return fixed, backup, {str(path): file_hash(path) for path in paths}
