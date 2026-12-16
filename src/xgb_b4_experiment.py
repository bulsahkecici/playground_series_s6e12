"""Train and validate a checkpointed, local B4-inspired depth-two XGBoost member."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import xgboost as xgb

from baseline import clean_references, normal
from compare_pipelines import add_encodings, categorical_frame, domain_features, encode_keys, target_rates
from experiment import (
    FOLDS, ROOT, RUNS, checked, file_hash, id_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, write_json, write_npz, write_run,
)
from reverse_blend_screen import fold_normal


SOURCE = "https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions"
ROUNDS = 1600
SMOOTHING = (5, 25, 100)
INNER_FOLDS = 4
CHECKPOINT_SECONDS = 60
BLEND_WEIGHT = 0.10
MIN_DISCOVERY_GAIN = 0.000020
TREE_PARAMETERS = dict(
    objective="binary:logistic", tree_method="hist", device="cpu", max_depth=2, max_bin=4096,
    num_parallel_tree=5, eta=0.05, min_child_weight=12, subsample=0.8, colsample_bytree=0.5,
    reg_lambda=20, reg_alpha=0.1, seed=0, seed_per_iteration=True,
)
HIERARCHY_FIELDS = (
    "monthly_income", "salary_hike_pct", "years_at_company", "total_working_years",
    "overtime_hours_per_week", "manager_support_score", "burnout_score",
    "engagement_score", "work_life_balance_score",
)


def past(deadline):
    return deadline is not None and datetime.now(timezone.utc) >= deadline


def make_features(inputs):
    order = positions(inputs.test_ids, inputs.sample_ids, "test order")
    combined = pd.concat([inputs.train, inputs.test.iloc[order]], ignore_index=True)
    decimal = combined.select_dtypes(include="floating")
    income = combined["monthly_income"].to_numpy()
    tokens = {f"{name}_integer": np.rint(values.to_numpy() * 10).astype(np.int64) // 10
              for name, values in decimal.items()}
    tokens["monthly_income_prefix"] = np.where(income >= 10_000, income // 100, income // 10)
    tokens["monthly_income_suffix"] = np.where(income >= 10_000, income % 100 + 10, income % 10)
    hierarchy_keys = combined[list(HIERARCHY_FIELDS)].add_suffix("_hierarchical")
    keys = pd.concat([combined, pd.DataFrame(tokens), hierarchy_keys], axis=1)
    codes, sizes = encode_keys(keys)

    hierarchy = {}
    for column, name in enumerate(HIERARCHY_FIELDS, start=len(keys.columns) - len(HIERARCHY_FIELDS)):
        values = keys.iloc[:, column].unique()
        divisor = 100 if name == "monthly_income" else 5
        coarse_step = 10 if name == "monthly_income" else 2
        ticks = values if name == "monthly_income" else np.rint(values * 10).astype(np.int64)
        value_to_middle, middle = pd.factorize(ticks // divisor)
        middle_to_coarse, _ = pd.factorize(middle // coarse_step)
        hierarchy[column] = (value_to_middle, middle_to_coarse)

    raw = domain_features(combined).assign(
        income_per_experience=combined.monthly_income / (1 + combined.total_working_years),
        promotion_gap_ratio=combined.years_since_promotion / (1 + combined.years_at_company),
        commute_by_mode=combined.commute_minutes * combined.work_mode.ne("Remote"),
        overtime_plus_commute=combined.overtime_hours_per_week + combined.commute_minutes / 6,
        engagement_times_support=combined.engagement_score * combined.manager_support_score,
        overtime_times_balance=combined.overtime_hours_per_week * combined.work_life_balance_score,
        burnout_times_engagement=combined.burnout_score * combined.engagement_score,
        support_minus_review=combined.manager_support_score - combined.last_review_score,
    )
    raw = categorical_frame(raw.astype({"uses_ai_tools_at_work": np.int8}))
    numeric = raw.select_dtypes(include="number").columns
    raw = raw.astype(dict.fromkeys(numeric, np.float32))
    names = [f"rate_{name}_m{smoothing}" for smoothing in SMOOTHING for name in keys]
    if len(raw.columns) + len(names) != 190:
        raise ValueError("Expected 190 B4-inspired columns")
    return raw, codes, sizes, hierarchy, names


def map_rates(features, y, fitting, rows):
    _, codes, sizes, hierarchy, _ = features
    frames = []
    for smoothing in SMOOTHING:
        hierarchy_smoothing = {column: (*mappings, (2 * smoothing, smoothing, smoothing))
                               for column, mappings in hierarchy.items()}
        frames.append(target_rates(codes, sizes, y, fitting, rows, smoothing=smoothing,
                                   hierarchies=hierarchy_smoothing))
    return np.column_stack(frames)


def training_matrix(features, labels, fit, splits):
    raw, _, _, _, names = features
    rates = np.empty((len(fit), len(names)), dtype=np.float32)
    for inner_fit, inner_hold in splits:
        rates[inner_hold] = map_rates(features, labels, fit[inner_fit], fit[inner_hold])
    return add_encodings(raw.iloc[fit], rates, names)


def save_checkpoint(booster, path, fingerprint):
    booster.set_attr(fingerprint=fingerprint)
    temporary = path.with_name(".checkpoint.tmp.ubj")
    booster.save_model(temporary)
    temporary.replace(path)


def train(booster, data, labels, params, checkpoint, fingerprint, deadline, *, rounds=ROUNDS):
    matrix = xgb.QuantileDMatrix(data, label=labels, enable_categorical=True,
                                 max_bin=params["max_bin"], nthread=params["nthread"])
    booster = xgb.Booster(params, cache=[matrix], model_file=booster)
    completed = booster.num_boosted_rounds()
    checkpoint_time = monotonic()
    print(f"Starting at boost round {completed}/{rounds}", flush=True)
    for step in range(completed, rounds):
        if past(deadline):
            break
        booster.update(matrix, step)
        elapsed = monotonic() - checkpoint_time
        if elapsed >= CHECKPOINT_SECONDS:
            save_checkpoint(booster, checkpoint, fingerprint)
            print(f"Checkpoint / round {step + 1}/{rounds}", flush=True)
            checkpoint_time = monotonic()
    if booster.num_boosted_rounds() > completed:
        save_checkpoint(booster, checkpoint, fingerprint)
    return booster


def fit_fold(inputs, features, seed, fold, output, deadline, parameters, protocol):
    fit, _, hold = inputs.split(seed, fold)
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(protocol, seed=seed, fold=fold, input_sha256=inputs.hashes,
                    fit_id_sha256=id_hash(inputs.ids[fit]), fit_y_sha256=id_hash(inputs.y[fit]))
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    metrics_path = output / "metrics.json"
    oof_path, test_path = output / "oof.npz", output / "test.npz"
    checkpoint = output / "checkpoint.ubj"
    if metrics_path.is_file():
        existing = json.loads(metrics_path.read_text())
        files = (oof_path, test_path, checkpoint)
        if existing["fingerprint"] != fingerprint or any(
            file_hash(path) != existing["output_sha256"][path.name] for path in files
        ):
            raise ValueError(f"{output}: completed fold failed provenance checks")
        return existing

    booster = None
    if checkpoint.is_file():
        booster = xgb.Booster(model_file=checkpoint, params=dict(nthread=parameters["nthread"]))
        if booster.attr("fingerprint") != fingerprint or not 0 < booster.num_boosted_rounds() <= ROUNDS:
            raise ValueError(f"{checkpoint}: incompatible training checkpoint")
    start = monotonic()
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed * 100 + fold)
    splits = list(inner.split(fit, inputs.y[fit]))
    if booster is None or booster.num_boosted_rounds() < ROUNDS:
        params = dict(parameters, base_score=float(inputs.y[fit].mean()))
        booster = train(booster, training_matrix(features, inputs.y, fit, splits), inputs.y[fit], params,
                        checkpoint, fingerprint, deadline)
    if booster.num_boosted_rounds() != ROUNDS or past(deadline):
        return None

    raw, _, _, _, names = features
    scoring_rows = np.r_[hold, len(inputs.ids) + np.arange(len(inputs.sample_ids))]
    scores = np.zeros(len(scoring_rows))
    for inner_fit, _ in splits:
        if past(deadline):
            return None
        rates = map_rates(features, inputs.y, fit[inner_fit], scoring_rows)
        prepared = add_encodings(raw.iloc[scoring_rows], rates, names)
        scores += booster.inplace_predict(prepared) / len(splits)
    validation = checked(scores[:len(hold)], len(hold), "fold validation")
    test = checked(scores[len(hold):], len(inputs.sample_ids), "fold test")
    write_npz(oof_path, id=inputs.ids[hold], y=inputs.y[hold], fold=inputs.folds[hold], attrition=validation)
    write_npz(test_path, id=inputs.sample_ids, attrition=test)
    auc = float(roc_auc_score(inputs.y[hold], validation))
    report = dict(metadata, fingerprint=fingerprint, rounds_completed=ROUNDS, rows=len(hold), oof_auc=auc,
                  seconds_this_process=monotonic() - start,
                  output_sha256={path.name: file_hash(path) for path in (oof_path, test_path, checkpoint)})
    write_json(metrics_path, report)
    print(f"Seed {seed} fold {fold}: member AUC {auc:.9f}", flush=True)
    return report


def run_seed(seed, output, features, inputs, parameters, protocol, deadline):
    oof = np.empty(len(inputs.ids))
    test_folds, fold_reports = [], []
    fixed, reference, sources = clean_references(inputs, seed)
    reference_by_fold = fold_normal(reference, inputs.folds)
    for fold in FOLDS:
        if past(deadline):
            return None
        print(f"Seed {seed} fold {fold}", flush=True)
        folder = output / f"fold{fold}"
        report = fit_fold(inputs, features, seed, fold, folder, deadline, parameters, protocol)
        if report is None:
            return None
        hold = inputs.folds == fold
        oof[hold] = read_predictions(folder / "oof.npz", inputs.ids[hold],
                                     y=inputs.y[hold], folds=inputs.folds[hold])
        blend = ndtr((1 - BLEND_WEIGHT) * reference_by_fold[hold] + BLEND_WEIGHT * normal(oof[hold]))
        gain = float(roc_auc_score(inputs.y[hold], blend) - roc_auc_score(inputs.y[hold], reference[hold]))
        fold_reports.append(dict(report, blend_delta=gain))
        test_folds.append(read_predictions(folder / "test.npz", inputs.sample_ids))
        print(f"Seed {seed} fold {fold}: paired delta {gain:+.9f}", flush=True)
    score = ndtr((1 - BLEND_WEIGHT) * reference_by_fold + BLEND_WEIGHT * fold_normal(oof, inputs.folds))
    averaged = np.mean(test_folds, axis=0)
    result = paired_metrics(inputs.y, inputs.folds, score, reference)
    reference_auc = float(roc_auc_score(inputs.y, fixed))
    report = dict(protocol, fold_seed=seed, member_auc=float(roc_auc_score(inputs.y, oof)),
                  fixed_baseline_auc=reference_auc, paired_blend=result, reference_sources=sources,
                  fold_reports=fold_reports)
    write_run(output, inputs, oof, averaged, report)
    print(f"Seed {seed}: paired AUC {result['oof_auc']:.9f}, {result['delta']:+.9f}, "
          f"{result['folds_better']}/5", flush=True)
    return inputs, score, averaged, report


def run(args):
    settings = dict(TREE_PARAMETERS, nthread=args.threads)
    protocol = dict(
        source=SOURCE, source_member="m016_xgb_b4_bin4096_npt5", recipe="local approximation",
        source_unavailable=["feature definitions", "target-rate smoothing", "training schedule"],
        local_differences=["CPU histogram", "four inner folds", "local B4-inspired feature reconstruction"],
        rounds=ROUNDS, smoothing=SMOOTHING, blend_weight=BLEND_WEIGHT,
        min_discovery_gain=MIN_DISCOVERY_GAIN, inner_folds=INNER_FOLDS, settings=settings,
        versions=package_versions("numpy", "pandas", "scikit-learn", "xgboost"),
        code_sha256={name: file_hash(ROOT / "src" / name) for name in (
            "xgb_b4_experiment.py", "compare_pipelines.py", "experiment.py", "baseline.py", "reverse_blend_screen.py",
        )},
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = args.output_dir / "protocol.json"
        if protocol_path.is_file() and json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("Run directory contains a different protocol")
        write_json(protocol_path, protocol)
        inputs = load_inputs(ROOT / "data", ROOT / "artifacts/folds/stratified5_seed42.csv", features=True)
        features = make_features(inputs)
        discovery = run_seed(42, args.output_dir / "seed42", features, inputs, settings, protocol, args.deadline)
        if discovery is None:
            return
        _, blend, test, discovery_report = discovery
        discovery_pair = discovery_report["paired_blend"]
        if not discovery_pair["passes"] or discovery_pair["delta"] < MIN_DISCOVERY_GAIN or past(args.deadline):
            return
        second = load_inputs(ROOT / "data", ROOT / "artifacts/folds/stratified5_seed7.csv")
        np.testing.assert_array_equal(inputs.ids, second.ids)
        np.testing.assert_array_equal(inputs.sample_ids, second.sample_ids)
        validated = run_seed(7, args.output_dir / "seed7", features, second, settings, protocol, args.deadline)
        if validated is None or not validated[3]["paired_blend"]["passes"]:
            return
        fallback_path = RUNS / "final_fallback_verified/candidate1/submission.csv"
        baseline_test = read_predictions(fallback_path, inputs.sample_ids)
        final_test = ndtr((1 - BLEND_WEIGHT) * normal(baseline_test) + BLEND_WEIGHT * normal(test))
        write_run(args.output_dir / "candidate", inputs, blend, final_test,
                  dict(protocol, seed42=discovery_pair, seed7=validated[3]["paired_blend"],
                       reference_test_sha256=file_hash(fallback_path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--deadline", type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.threads < 1 or (args.deadline is not None and args.deadline.tzinfo is None):
        parser.error("Provide positive threads and a timezone-aware deadline")
    run(args)


if __name__ == "__main__":
    main()
