"""Train a checkpointed depth-four CatBoost with cross-fitted logistic margins."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from baseline import clean_references, normal
from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, checked, file_hash, id_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, write_json, write_npz, write_run,
)


NOMINAL = ("gender", "marital_status", "education_level", "department", "job_role", "work_mode",
           "uses_ai_tools_at_work")
SCORES = ("manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score",
          "last_review_score", "perceived_ai_job_risk")
PAIRS = (("engagement_score", "performance_rating"), ("overtime_hours_per_week", "work_life_balance_score"),
         ("engagement_score", "salary_hike_pct"))
CATBOOST = dict(iterations=1500, depth=4, learning_rate=0.12, l2_leaf_reg=10.0, border_count=254,
                random_strength=1.0, max_ctr_complexity=1, loss_function="Logloss", random_seed=42,
                task_type="CPU", use_best_model=False)
GLM = dict(C=0.5, max_iter=500)
SNAPSHOT_SECONDS = 60
MIN_GAIN = 0.000020
BLEND_WEIGHT = 0.10


def parts(values):
    return np.floor(values + 1e-9).astype(np.int64)


def fixed_blend(control, member):
    return expit((1.0 - BLEND_WEIGHT) * normal(control) + BLEND_WEIGHT * normal(member))


def logistic_features(frame, numeric, decimals):
    features = frame[list(numeric)].astype(float)
    for name in decimals:
        integer = parts(frame[name])
        features[f"decimal_{name}"] = frame[name] - integer
        features[f"integer_{name}"] = integer
    for name in NOMINAL:
        features[name] = frame[name].astype(str)
    return features


def catboost_features(frame, numeric, decimals):
    features = frame[list(numeric)].astype(float)
    for name in NOMINAL:
        features[name] = pd.Categorical(frame[name].astype(str))
    for name in decimals:
        features[f"exact_{name}"] = pd.Categorical(frame[name].astype(str))
    for name in SCORES:
        features[f"integer_{name}"] = pd.Categorical(parts(frame[name]).astype(str))
        tenth = np.rint(frame[name] * 10).astype(np.int64) % 10
        features[f"tenth_{name}"] = pd.Categorical(tenth.astype(str))
    for left, right in PAIRS:
        features[f"pair_{left}_{right}"] = pd.Categorical(frame[left].astype(str) + "_" + frame[right].astype(str))
    return features


def crossfit_margins(train, labels, hold, test, numeric, decimals):
    continuous = list(numeric) + [f"decimal_{name}" for name in decimals]
    discrete = list(NOMINAL) + [f"integer_{name}" for name in decimals]
    # Centering the one-hot columns only shifts the unpenalized intercept.
    categorical = make_pipeline(OneHotEncoder(handle_unknown="ignore"), StandardScaler(with_mean=False))
    transform = ColumnTransformer([
        ("continuous", StandardScaler(), continuous), ("discrete", categorical, discrete),
    ], sparse_threshold=1.0)
    pipeline = make_pipeline(transform, LogisticRegression(**GLM))
    split = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    margins = np.full(len(train), np.nan)
    with threadpool_limits(limits=1):
        for fit, held in split.split(train, labels):
            pipeline.fit(train.iloc[fit], labels[fit])
            margins[held] = pipeline.decision_function(train.iloc[held])
        pipeline.fit(train, labels)
        return margins, pipeline.decision_function(hold), pipeline.decision_function(test)


def offsets(directory, fingerprint, tables, rows, inputs, numeric, decimals):
    fit, hold = rows
    train, test = tables
    expected = (inputs.ids[fit], inputs.ids[hold], inputs.sample_ids)
    path = directory / "margins.npz"
    manifest = directory / "margins.json"
    if manifest.is_file():
        report = json.loads(manifest.read_text())
        if report["fingerprint"] != fingerprint or report["sha256"] != file_hash(path):
            raise ValueError(f"{directory}: logistic margins do not match the current fold")
    else:
        if (directory / "training.cbsnapshot").exists():
            raise ValueError(f"{directory}: snapshot exists without its original logistic margins")
        started = perf_counter()
        margins = crossfit_margins(train.iloc[fit], inputs.y[fit], train.iloc[hold], test, numeric, decimals)
        values = {}
        for split, ids, margin in zip(("fit", "hold", "test"), expected, margins, strict=True):
            values[f"{split}_id"] = ids
            values[f"{split}_margin"] = checked(margin, len(ids), split, probability=False)
        write_npz(path, **values)
        write_json(manifest, dict(fingerprint=fingerprint, sha256=file_hash(path), seconds=perf_counter() - started))
    with np.load(path, allow_pickle=False) as archive:
        result = []
        for split, ids in zip(("fit", "hold", "test"), expected, strict=True):
            np.testing.assert_array_equal(archive[f"{split}_id"], ids, err_msg=str(path))
            result.append(checked(archive[f"{split}_margin"], len(ids), split, probability=False))
    return result


def run_fold(inputs, cat_tables, glm_tables, features, metadata, fold, directory):
    fit, _, hold = inputs.split(metadata["fold_seed"], fold)
    directory.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(metadata, fold=fold, fit_id_sha256=id_hash(inputs.ids[fit]),
                       fit_y_sha256=id_hash(inputs.y[fit]))
    oof_path, test_path = directory / "oof.npz", directory / "test.npz"
    report_path = directory / "metrics.json"
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            if report["fingerprint"] != fingerprint or any(
                file_hash(path) != report["output_sha256"][path.name] for path in (oof_path, test_path)
            ):
                raise ValueError(f"{directory}: existing results do not match the current fold")
        else:
            started = perf_counter()
            numeric, decimals = features
            fit_margin, hold_margin, test_margin = offsets(directory, fingerprint, glm_tables, (fit, hold), inputs,
                                                           numeric, decimals)
            train, test = cat_tables
            held = train.iloc[hold]
            categorical = train.select_dtypes(include="category").columns.to_list()
            threads = metadata["threads"]
            model = CatBoostClassifier(**CATBOOST, thread_count=threads, allow_writing_files=True,
                                       train_dir=str(directory.resolve()), verbose=250)
            print(f"Fold {fold}: logistic AUC {roc_auc_score(inputs.y[hold], hold_margin):.9f}; training CatBoost",
                  flush=True)
            model.fit(Pool(train.iloc[fit], inputs.y[fit], cat_features=categorical, baseline=fit_margin),
                      save_snapshot=True, snapshot_file=str((directory / "training.cbsnapshot").resolve()),
                      snapshot_interval=SNAPSHOT_SECONDS)

            def predict(frame, margin=None):
                pool = Pool(frame, cat_features=categorical, baseline=margin)
                return model.predict(pool, prediction_type="RawFormulaVal", thread_count=threads)

            probe = held.iloc[:16]
            np.testing.assert_allclose(predict(probe, hold_margin[:len(probe)]) - predict(probe),
                                       hold_margin[:len(probe)], rtol=1e-6, atol=1e-6)
            oof_raw, test_raw = predict(held, hold_margin), predict(test, test_margin)
            write_npz(oof_path, id=inputs.ids[hold], y=inputs.y[hold], fold=inputs.folds[hold],
                      attrition=expit(oof_raw), log_odds=oof_raw)
            write_npz(test_path, id=inputs.sample_ids, attrition=expit(test_raw), log_odds=test_raw)
            report = dict(fingerprint=fingerprint, tree_count=int(model.tree_count_),
                          oof_auc=float(roc_auc_score(inputs.y[hold], oof_raw)),
                          glm_auc=float(roc_auc_score(inputs.y[hold], hold_margin)),
                          seconds=perf_counter() - started, margins_sha256=file_hash(directory / "margins.npz"),
                          output_sha256={path.name: file_hash(path) for path in (oof_path, test_path)})
            write_json(report_path, report)
    print(f"Fold {fold}: AUC {report['oof_auc']:.9f} ({report['seconds']:.1f} seconds)", flush=True)
    return (hold, read_predictions(oof_path, inputs.ids[hold], y=inputs.y[hold], folds=inputs.folds[hold], key="log_odds"),
            read_predictions(test_path, inputs.sample_ids, key="log_odds"), report)


def run(args):
    inputs = load_inputs(ROOT / "data", ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv", features=True)
    train = inputs.train
    test = inputs.test.iloc[positions(inputs.test_ids, inputs.sample_ids, "test")]
    numeric = [name for name in train if name not in NOMINAL]
    decimals = [name for name in numeric if train[name].dtype.kind == "f"]
    metadata = dict(model="catboost_regularized", fold_seed=args.seed, threads=args.threads, input_sha256=inputs.hashes,
                    settings=dict(catboost=CATBOOST, glm=GLM, glm_inner_folds=4, snapshot_seconds=SNAPSHOT_SECONDS,
                                  blend_weight=BLEND_WEIGHT, min_auc_gain=MIN_GAIN, numeric=numeric, decimals=decimals,
                                  pair_features=[list(pair) for pair in PAIRS]),
                    source_sha256={name: file_hash(Path(__file__).with_name(name)) for name in (
                        "catboost_regularized.py", "baseline.py", "experiment.py",
                    )}, versions=package_versions("catboost", "numpy", "pandas", "scikit-learn", "scipy"))
    glm_tables = tuple(logistic_features(frame, numeric, decimals) for frame in (train, test))
    cat_tables = tuple(catboost_features(frame, numeric, decimals) for frame in (train, test))
    oof_raw = np.full(len(inputs.ids), np.nan)
    forecasts, reports = [], []
    for fold in FOLDS if args.fold is None else (args.fold,):
        held, values, forecast, report = run_fold(inputs, cat_tables, glm_tables, (numeric, decimals), metadata,
                                                  fold, args.output_dir / f"fold{fold}")
        oof_raw[held] = values
        forecasts.append(forecast)
        reports.append(report)
    if args.fold is not None:
        return

    test_raw = np.mean(forecasts, axis=0)
    oof, forecast = expit(oof_raw), expit(test_raw)
    _, control, baseline_sources = clean_references(inputs, args.seed)
    blend = np.empty(len(inputs.ids))
    for fold in FOLDS:
        held = inputs.folds == fold
        blend[held] = fixed_blend(control[held], oof[held])
    result = paired_metrics(inputs.y, inputs.folds, blend, control)
    passed = result["passes"] and (args.seed != 42 or result["delta"] >= MIN_GAIN)
    metrics = dict(metadata, folds=reports, baseline_sources=baseline_sources, blend=result, passes_seed_gate=passed,
                   standalone=paired_metrics(inputs.y, inputs.folds, oof, control))
    write_run(args.output_dir, inputs, oof, forecast, metrics, oof_extra=dict(log_odds=oof_raw, fixed_blend=blend),
              test_extra=dict(log_odds=test_raw, by_fold=np.column_stack(forecasts)))
    if args.seed == 42:
        baseline_path = RUNS / "final_fallback_verified/candidate1/test.npz"
        test_control = read_predictions(baseline_path, inputs.sample_ids)
        write_run(args.output_dir / "blend", inputs, blend, fixed_blend(test_control, forecast),
                  dict(metrics, control_test_sha256=file_hash(baseline_path)))
    print(json.dumps(dict(result, passes_seed_gate=passed), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
