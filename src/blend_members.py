"""Compare a fixed normal-rank blend with the separately evaluated S6E12 incumbent."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from compare_pipelines import ROOT
from train_reference import file_hash, probabilities, unique_ids


RUNS = ROOT / "artifacts/runs"
MAIN_TEST = ROOT / "submissions/lgb_spline4_cat7_blend_seed42.csv"


def incumbent(seed):
    if seed == 7:
        run = RUNS / "lgb_spline4_cat7_blend_seed7"
        with np.load(run / "oof.npz") as data:
            ids, labels, folds, scores = (data[key] for key in ("id", "y", "fold", "attrition"))
        return ids, labels, folds, scores, run / "submission.csv"

    with np.load(RUNS / "lgb_spline_leaves4_extended/oof.npz") as data:
        ids, labels, folds, lightgbm = (data[key] for key in ("id", "y", "fold", "attrition"))
    path = ROOT / "artifacts/overnight/2026-12-10/catboost/catboost/depth7_oof.csv"
    catboost = pd.read_csv(path, float_precision="round_trip")
    if len(unique_ids(catboost, str(path))) != len(ids):
        raise ValueError("Unexpected CatBoost OOF coverage.")
    catboost = catboost.set_index("id").loc[ids]
    np.testing.assert_array_equal(catboost["y"], labels)
    np.testing.assert_array_equal(catboost["fold"], folds)
    scores = 0.75 * lightgbm + 0.25 * catboost["attrition"].to_numpy()
    return ids, labels, folds, scores, MAIN_TEST


def normal_scores(values):
    return ndtri((rankdata(values) - 0.5) / len(values))


def test_probabilities(path, sample_ids):
    frame = pd.read_csv(path, float_precision="round_trip")
    ids = unique_ids(frame, str(path))
    if len(ids) != len(sample_ids) or not ids.equals(sample_ids):
        raise ValueError(f"{path} does not follow the sample submission IDs.")
    return probabilities(frame["attrition"].to_numpy(), len(sample_ids), str(path))


def compare(seed, members, output):
    ids, labels, folds, main_scores, main_test = incumbent(seed)
    sample = pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["id"])
    sample_ids = unique_ids(sample, "sample_submission.csv")
    fold_path = ROOT / f"artifacts/folds/stratified5_seed{seed}.csv"
    fold_map = pd.read_csv(fold_path).set_index("id")
    np.testing.assert_array_equal(folds, fold_map.loc[ids, "fold"])
    base_weight = 1 - sum(weight for weight, _ in members)
    oof = base_weight * normal_scores(probabilities(main_scores, len(ids), "Incumbent OOF"))
    test = base_weight * normal_scores(test_probabilities(main_test, sample_ids))
    report = {"fold_seed": seed, "incumbent_weight": base_weight, "members": []}
    for weight, run in members:
        oof_path = run / "oof.npz"
        test_path = run / "submission.csv"
        with np.load(oof_path) as data:
            member_ids = pd.Index(data["id"])
            if not member_ids.is_unique or len(member_ids) != len(ids):
                raise ValueError(f"{oof_path} has invalid train identity coverage.")
            positions = member_ids.get_indexer(ids)
            if (positions < 0).any():
                raise ValueError(f"{oof_path} is missing train IDs.")
            np.testing.assert_array_equal(data["y"][positions], labels)
            np.testing.assert_array_equal(data["fold"][positions], folds)
            validation = probabilities(data["attrition"][positions], len(ids), str(oof_path))
        oof += weight * normal_scores(validation)
        test += weight * normal_scores(test_probabilities(test_path, sample_ids))
        report["members"].append({
            "run": run.name,
            "weight": weight,
            "oof_auc": float(roc_auc_score(labels, validation)),
            "sha256": {"oof": file_hash(oof_path), "test": file_hash(test_path)},
        })

    # The inverse normal transform preserves the blend's ranking and gives values in [0, 1].
    oof, test = ndtr(oof), ndtr(test)
    base_auc = float(roc_auc_score(labels, main_scores))
    oof_auc = float(roc_auc_score(labels, oof))
    fold_scores = []
    for fold in sorted(np.unique(folds)):
        hold = folds == fold
        before = float(roc_auc_score(labels[hold], main_scores[hold]))
        after = float(roc_auc_score(labels[hold], oof[hold]))
        fold_scores.append({"fold": int(fold), "incumbent_auc": before, "auc": after, "delta": after - before})
    report.update({
        "train_rows": len(ids), "test_rows": len(sample_ids),
        "incumbent_auc": base_auc, "oof_auc": oof_auc, "delta": oof_auc - base_auc,
        "folds_better": sum(row["delta"] > 0 for row in fold_scores), "folds": fold_scores,
        "fold_sha256": file_hash(fold_path), "incumbent_test_sha256": file_hash(main_test),
    })
    pd.DataFrame({"id": sample_ids, "attrition": test}).to_csv(output / "submission.csv", index=False)
    np.savez_compressed(output / "oof.npz", id=ids, y=labels, fold=folds, attrition=oof)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 7), required=True)
    parser.add_argument("--member", nargs=2, action="append", required=True, metavar=("WEIGHT", "RUN_DIR"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        members = [(float(weight), Path(path).resolve()) for weight, path in args.member]
    except ValueError as error:
        parser.error(str(error))
    if any(not math.isfinite(w) or w <= 0 for w, _ in members) or sum(w for w, _ in members) >= 1:
        parser.error("Member weights must be positive and sum to less than 1.")
    if len({path for _, path in members}) != len(members):
        parser.error("Each member directory must be distinct.")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        run = Path(scratch) / "run"
        run.mkdir()
        report = compare(args.seed, members, run)
        run.rename(output)
    print(f"OOF AUC {report['oof_auc']:.9f}, delta {report['delta']:+.9f}, {report['folds_better']}/5 folds")


if __name__ == "__main__":
    main()
