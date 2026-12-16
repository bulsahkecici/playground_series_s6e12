"""Verify matched GenTF branches and measure their fixed contribution to the reverse ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

from baseline import clean_references, normal
from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, file_hash, id_hash, load_inputs, paired_metrics, read_predictions, write_json, write_run,
)


WEIGHT = 0.10
MARGIN = 0.000020
ARMS = ("pure", "hybrid")
REVERSE = RUNS / "final_fallback_verified/candidate1"
TRAINING_KEYS = ("settings", "field_order", "model_seed", "common_epochs", "bce_weight", "device",
                 "accelerator", "threads", "versions", "code_sha256")


def read_arm(folder, phase, inputs, seed, fold):
    fit, _, hold = inputs.split(seed, fold)
    arm = folder / phase
    manifest = arm / "metrics.json"
    record = json.loads(manifest.read_text())
    fingerprint = record["fingerprint"]
    expected = {"oof.npz", "test.npz"} if seed == 42 else {"oof.npz"}
    if (
        fingerprint["input_sha256"] != inputs.hashes or fingerprint["phase"] != phase
        or (fingerprint["fold_seed"], fingerprint["fold"]) != (seed, fold)
        or fingerprint["fit_id_sha256"] != id_hash(inputs.ids[fit])
        or fingerprint["fit_label_sha256"] != id_hash(inputs.y[fit])
        or fingerprint["shared_checkpoint_sha256"] != file_hash(folder / "shared.pt")
        or fingerprint["common_epochs"] != 8 or fingerprint["bce_weight"] != 0.25
        or record["epochs_completed"] != 10 or set(record["files_sha256"]) != expected
        or any(file_hash(arm / name) != digest for name, digest in record["files_sha256"].items())
    ):
        raise ValueError(f"{arm}: invalid model provenance or missing prediction file")
    oof = read_predictions(arm / "oof.npz", inputs.ids[hold], y=inputs.y[hold], folds=inputs.folds[hold], key="log_odds")
    if not np.isclose(roc_auc_score(inputs.y[hold], oof), record["oof_auc"], rtol=0, atol=1e-12):
        raise ValueError(f"{arm}: claimed AUC differs from verified predictions")
    test = read_predictions(arm / "test.npz", inputs.sample_ids, key="log_odds") if seed == 42 else None
    return oof, test, record, file_hash(manifest)


def evaluate(root, seed, folds):
    inputs = load_inputs(ROOT / "data", ROOT / f"artifacts/folds/stratified5_seed{seed}.csv")
    _, control, sources = clean_references(inputs, seed)
    blends = {name: np.full(len(inputs.ids), np.nan) for name in ARMS}
    test_members = []
    rows = []
    training = None
    for fold in folds:
        folder = root / f"seed{seed}_fold{fold}"
        _, _, hold = inputs.split(seed, fold)
        records = {name: read_arm(folder, name, inputs, seed, fold) for name in ARMS}
        pure, hybrid = (records[name][2]["fingerprint"].copy() for name in ARMS)
        for fingerprint in (pure, hybrid):
            fingerprint.pop("phase")
        common_losses = [records[name][2]["losses"][:8] for name in ARMS]
        if pure != hybrid or common_losses[0] != common_losses[1]:
            raise ValueError(f"{folder}: branches differ beyond the training objective")
        fold_training = {key: pure[key] for key in TRAINING_KEYS}
        if training is not None and fold_training != training:
            raise ValueError(f"{folder}: training recipe differs from the other folds")
        training = fold_training
        for name, (oof, _, _, _) in records.items():
            blends[name][hold] = ndtr((1 - WEIGHT) * normal(control[hold]) + WEIGHT * normal(oof))
        valid_y = inputs.y[hold]
        baseline_auc = float(roc_auc_score(valid_y, control[hold]))
        pure_auc, hybrid_auc = (float(roc_auc_score(valid_y, blends[name][hold])) for name in ARMS)
        rows.append(dict(fold=fold, control_auc=baseline_auc, pure_blend_auc=pure_auc, hybrid_blend_auc=hybrid_auc,
                         hybrid_delta=hybrid_auc - baseline_auc, objective_delta=hybrid_auc - pure_auc,
                         model_auc={name: float(roc_auc_score(valid_y, records[name][0])) for name in ARMS},
                         manifest_sha256={name: record[3] for name, record in records.items()}))
        if seed == 42:
            test_members.append(records["hybrid"][1])

    report = dict(seed=seed, weight=WEIGHT, training=training, baseline_sources=sources, folds=rows, input_sha256=inputs.hashes,
                  passed_pilot=len(folds) == 2 and all(row["hybrid_delta"] > 0 and row["objective_delta"] > 0 for row in rows))
    if list(folds) == list(FOLDS):
        report["vs_control"] = paired_metrics(inputs.y, inputs.folds, blends["hybrid"], control)
        report["vs_pure"] = paired_metrics(inputs.y, inputs.folds, blends["hybrid"], blends["pure"])
        evidence = report["vs_control"]
        report["passed_split"] = (evidence["passes"] and report["vs_pure"]["delta"] > 0
                                  and (seed == 7 or evidence["delta"] >= MARGIN))
    return report, inputs, blends["hybrid"], test_members


def publish(root):
    discovery, inputs, oof, test_members = evaluate(root, 42, FOLDS)
    validation, _, _, _ = evaluate(root, 7, FOLDS)
    if discovery["training"] != validation["training"]:
        raise ValueError("The training recipe must match across both saved splits")
    if not all(report["passed_split"] for report in (discovery, validation)):
        raise ValueError("Hybrid blend must pass both saved splits before export")
    test_path = REVERSE / "test.npz"
    baseline_manifest = json.loads((REVERSE / "metrics.json").read_text())
    if file_hash(test_path) != baseline_manifest["output_sha256"]["test.npz"]:
        raise ValueError("Verified reverse test file has changed")
    test = read_predictions(test_path, inputs.sample_ids)
    member = np.mean(test_members, axis=0)
    blended_test = ndtr((1 - WEIGHT) * normal(test) + WEIGHT * normal(member))
    report = dict(discovery=discovery, validation=validation, reference_test_sha256=file_hash(test_path))
    write_run(root / "candidate", inputs, oof, blended_test, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUNS / "overnight_hybrid")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.publish:
        publish(args.run_dir)
        return
    folds = (0, 2) if args.pilot else FOLDS
    result, _, _, _ = evaluate(args.run_dir, args.seed, folds)
    suffix = "pilot" if args.pilot else "comparison"
    write_json(args.run_dir / f"seed{args.seed}_{suffix}.json", result)
    print(json.dumps(result.get("vs_control", result["folds"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
