"""Validate a GenTF fold export and measure its paired contribution."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from blend_members import RUNS, incumbent, normal_scores
from compare_pipelines import ROOT


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def compare(directory):
    metrics = json.loads((directory / "gentf_full_metrics.json").read_text())
    validation = pd.read_csv(directory / "gentf_full_val.csv", float_precision="round_trip")
    seed, fold = metrics["fold_seed"], metrics["fold"]
    if seed not in (42, 7) or not 0 <= fold <= 4:
        raise ValueError("Unknown GenTF validation split.")
    ids, labels, folds, base, _ = incumbent(seed)
    held = folds == fold
    np.testing.assert_array_equal(validation["id"], ids[held])
    np.testing.assert_array_equal(validation["target"], labels[held])
    np.testing.assert_array_equal(validation["fold"], folds[held])
    if (metrics["fit_rows"], metrics["val_rows"]) != (int((~held).sum()), int(held.sum())):
        raise ValueError("Unexpected GenTF training or validation row count.")
    test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"])["id"]
    expected = {
        "train_id": digest(ids),
        "folds": digest(folds),
        f"fold{fold}_fit_id": digest(ids[~held]),
        f"fold{fold}_val_id": digest(ids[held]),
        "test_id": digest(test_ids),
    }
    if metrics["hashes"] != expected:
        raise ValueError("The GenTF input or fold hashes do not match the local reference.")

    settings = metrics["settings"]
    schedule = (settings["epochs"], settings["selected_epoch"], len(metrics["train_loss_by_epoch"]))
    if schedule != (20, 20, 20) or not np.isfinite(metrics["train_loss_by_epoch"]).all():
        raise ValueError("The fixed 20-epoch GenTF schedule was not completed.")
    if settings["validation_orders"] != 32:
        raise ValueError("Expected validation scores averaged over 32 field orders.")
    if settings["test_orders"]:
        test = pd.read_csv(directory / "gentf_full_test.csv", float_precision="round_trip")
        np.testing.assert_array_equal(test["id"], test_ids)
        if not test["fold"].eq(fold).all() or not np.isfinite(test["log_odds"]).all():
            raise ValueError("Invalid GenTF test scores.")

    gen = validation["log_odds"].to_numpy()
    y = labels[held]
    auc = float(roc_auc_score(y, gen))
    if not np.isfinite(gen).all() or abs(auc - metrics["auc"]) > 1e-12:
        raise ValueError("The exported GenTF validation scores do not match the run metrics.")
    with np.load(RUNS / f"blend_realmlp_token_seed{seed}/oof.npz") as current:
        for key, values in (("id", ids), ("y", labels), ("fold", folds)):
            np.testing.assert_array_equal(current[key], values)
        candidate = current["attrition"][held]

    result = {"seed": seed, "fold": fold, "rows": len(y), "gentf_auc": auc, "comparisons": {}}
    gen_ranks = normal_scores(gen)
    for name, prediction in (("lightgbm_catboost", base[held]), ("lightgbm_catboost_realmlp", candidate)):
        baseline = float(roc_auc_score(y, prediction))
        ranks = normal_scores(prediction)
        blends = {}
        for weight in (0.15, 0.25):
            blended = float(roc_auc_score(y, (1 - weight) * ranks + weight * gen_ranks))
            blends[str(weight)] = {"auc": blended, "delta": blended - baseline}
        result["comparisons"][name] = {"baseline_auc": baseline, "rank_blends": blends}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = compare(args.run)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    temporary = args.run / ".marginal_comparison.tmp"
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(args.run / "marginal_comparison.json")
    print(text, end="")


if __name__ == "__main__":
    main()
