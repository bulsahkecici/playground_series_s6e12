"""Screen fixed rank blends of archived local predictions and export local CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from baseline import clean_references, normal
from experiment import (
    ROOT, RUNS, file_hash, load_inputs, package_versions, paired_metrics, read_predictions,
    reference_paths, write_json, write_run,
)
from reverse_blend_screen import MIN_DISCOVERY_GAIN, MIN_FOLD_WINS, fold_normal, verify_file


PAIRED = {
    "xgb": "xgb_value_te_seed{seed}",
    "xgb_lr": "xgb_value_te_lr_seed{seed}",
    "lgb_hier": "lgb_spline4_hier_seed{seed}",
    "lgb_engagement": "lgb_spline4_engagement_performance_seed{seed}",
    "tabm": "tabm_seed{seed}",
}
SEED42 = {
    "cat_gpu": "catboost_large_gpu_seed42_screen",
    "cat_regularized": "overnight_cat4_seed42",
    "xgb_b4": "overnight_blend_xgb_b4/seed42",
    "glm": "overnight_glm_seed42",
    "glm_smooth": "overnight_glm_smooth_seed42",
    "gentf23": "gentf_supervised_model23_seed42",
    "gentf_masked": "gentf_masked_model21_seed42",
}
PAIRED_GROUPS = {
    "xgb": {"xgb": 1.0},
    "xgb_pair": {"xgb": 0.5, "xgb_lr": 0.5},
    "lightgbm": {"lgb_hier": 0.5, "lgb_engagement": 0.5},
    "trees": {"xgb": 0.5, "lgb_hier": 0.25, "lgb_engagement": 0.25},
    "trees_tabm": {"xgb": 0.4, "lgb_hier": 0.2, "lgb_engagement": 0.2, "tabm": 0.2},
}
SEED42_GROUPS = {
    "cat_gpu": {"cat_gpu": 1.0},
    "catboost": {"cat_gpu": 0.5, "cat_regularized": 0.5},
    "glm": {"glm": 0.5, "glm_smooth": 0.5},
    "gentf": {"gentf23": 0.5, "gentf_masked": 0.5},
    "catboost_xgb": {"cat_gpu": 0.4, "cat_regularized": 0.2, "xgb_b4": 0.2, "xgb": 0.2},
    "catboost_xgb_glm": {
        "cat_gpu": 0.3, "cat_regularized": 0.15, "xgb_b4": 0.2, "xgb": 0.15,
        "glm": 0.1, "glm_smooth": 0.1,
    },
    "diverse": {"cat_gpu": 0.25, "cat_regularized": 0.15, "xgb_b4": 0.2, "glm_smooth": 0.2,
                "gentf23": 0.1, "gentf_masked": 0.1},
}


def recipes(groups):
    return {f"{name}_{weight}": {"control": 1 - weight / 100,
                                  **{member: fraction * weight / 100 for member, fraction in group.items()}}
            for name, group in groups.items() for weight in (5, 10, 15)}


def combine(weights, values):
    return ndtr(sum(weight * values[name] for name, weight in weights.items()))


def read_member(directory, inputs, seed):
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if metrics["input_sha256"] != inputs.hashes or metrics.get("fold_seed", seed) != seed:
        raise ValueError(f"{directory}: archived data or fold identity differs")
    paths = [directory / filename for filename in ("oof.npz", "test.npz")]
    digests = [verify_file(path, metrics["output_sha256"][path.name])
               if "output_sha256" in metrics else file_hash(path) for path in paths]
    oof = read_predictions(paths[0], inputs.ids, y=inputs.y, folds=inputs.folds)
    auc = float(roc_auc_score(inputs.y, oof))
    expected = metrics.get("oof_auc", metrics.get("member_auc", metrics.get("standalone", {}).get("oof_auc")))
    if expected is not None and not np.isclose(auc, expected, rtol=0, atol=1e-12):
        raise ValueError(f"{directory}: archived OOF AUC differs")
    report = dict(oof_auc=auc, metrics=str(metrics_path), metrics_sha256=file_hash(metrics_path),
                  files_sha256={str(path): digest for path, digest in zip(paths, digests, strict=True)},
                  checked_against_archived_file_hashes="output_sha256" in metrics)
    return oof, paths[1], report


def split_inputs(seed, members):
    inputs = load_inputs(ROOT / "data", ROOT / f"artifacts/folds/stratified5_seed{seed}.csv")
    _, control, control_sources = clean_references(inputs, seed)
    manifest = RUNS / "gentf_fixed_order/verification.json"
    archived = json.loads(manifest.read_text())
    reverse_oof = str(reference_paths(seed)[1])
    if control_sources[reverse_oof] != archived["splits"][str(seed)]["oof_sha256"]:
        raise ValueError(f"{reverse_oof}: archived control hash differs")
    values = {"control": fold_normal(control, inputs.folds)}
    report, test_paths = {}, {}
    for name, directory in members.items():
        member, test_path, report[name] = read_member(RUNS / directory.format(seed=seed), inputs, seed)
        values[name] = fold_normal(member, inputs.folds)
        test_paths[name] = test_path
    report["control"] = dict(oof_sources_sha256=control_sources, manifest_sha256=file_hash(manifest))
    return inputs, control, values, test_paths, report


def scores(inputs, control, values, trials):
    return {name: paired_metrics(inputs.y, inputs.folds, combine(weights, values), control)
            for name, weights in trials.items()}


def strongest(results):
    eligible = [name for name, result in results.items() if result["folds_better"] >= MIN_FOLD_WINS]
    return max(eligible or results, key=lambda name: results[name]["delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    paired, exploratory = recipes(PAIRED_GROUPS), recipes(SEED42_GROUPS)
    trials = paired | exploratory
    versions = package_versions("numpy", "pandas", "scipy", "scikit-learn")
    protocol = dict(recipes=trials, paired_recipes=list(paired), versions=versions,
                    discovery_seed=42, validation_seed=7, min_gain=MIN_DISCOVERY_GAIN,
                    min_folds_better=MIN_FOLD_WINS, script_sha256=file_hash(Path(__file__)))
    write_json(args.output_dir / "protocol.json", protocol)

    inputs, control, values, test_paths, sources = split_inputs(42, PAIRED | SEED42)
    discovery = scores(inputs, control, values, trials)
    paired_choice = strongest({name: discovery[name] for name in paired})
    exploratory_choice = strongest({name: discovery[name] for name in exploratory})
    write_json(args.output_dir / "discovery.json", dict(
        input_sha256=inputs.hashes, sources=sources, results=discovery,
        paired_choice=paired_choice, exploratory_choice=exploratory_choice,
    ))
    valid_inputs, valid_control, valid_values, _, valid_sources = split_inputs(7, PAIRED)
    validation = scores(valid_inputs, valid_control, valid_values, paired)
    write_json(args.output_dir / "validation.json", dict(
        input_sha256=valid_inputs.hashes, sources=valid_sources, results=validation,
        frozen_choice=paired_choice,
    ))

    test_control = RUNS / "gentf_fixed_order/submission.csv"
    archived = json.loads((test_control.parent / "verification.json").read_text())
    verify_file(test_control, archived["submission_sha256"])
    archived_scores = read_predictions(test_control, inputs.sample_ids)
    test_paths["control"] = test_control
    for name in (paired_choice, exploratory_choice):
        weights = trials[name]
        test_values = {member: normal(read_predictions(test_paths[member], inputs.sample_ids)) for member in weights}
        test = combine(weights, test_values)
        second = validation.get(name)
        gates = (discovery[name], second)
        passed = all(metric is not None and metric["delta"] >= MIN_DISCOVERY_GAIN
                     and metric["folds_better"] >= MIN_FOLD_WINS for metric in gates)
        report = dict(weights=weights, seed42=discovery[name], seed7=second, passes_two_splits=passed,
                      validation_input_sha256=valid_inputs.hashes if second else None,
                      test_sha256={str(test_paths[member]): file_hash(test_paths[member]) for member in weights},
                      test_spearman_vs_control=float(spearmanr(test, archived_scores).statistic), versions=versions)
        write_run(args.output_dir / name, inputs, combine(weights, values), test, report)
        print(json.dumps(dict(recipe=name, delta42=discovery[name]["delta"],
                              delta7=second["delta"] if second else None, passes=passed)), flush=True)


if __name__ == "__main__":
    main()
