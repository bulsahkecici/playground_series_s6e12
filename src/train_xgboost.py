"""Train fixed-round XGBoost with per-value TE and optional logistic margins."""

import argparse
import importlib.metadata
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from compare_pipelines import ROOT, SEED, add_encodings, cross_fitted_rates, encode_keys
from train_reference import FOLD_COUNT, file_hash, load_inputs, probabilities


ROUNDS = 1619
SMOOTHING = 20
INNER_FOLDS = 5
LOGISTIC_INNER_FOLDS = 4
LOGISTIC_PARAMETERS = {"C": 1.0, "solver": "lbfgs", "max_iter": 200, "tol": 1e-4}


def prepare_features(train, test):
    combined = pd.concat([train, test], ignore_index=True)
    combined["uses_ai_tools_at_work"] = combined["uses_ai_tools_at_work"].astype("int8")
    numeric = combined.select_dtypes(include="number").columns.to_list()
    categorical = combined.columns.difference(numeric, sort=False).to_list()
    combined = combined[numeric + categorical].astype(dict.fromkeys(categorical, "category"))
    encoded = encode_keys(combined[numeric])
    return combined.iloc[:len(train)], combined.iloc[len(train):], encoded, numeric


def logistic_margins(train, labels, held, test, model_path):
    numeric = train.select_dtypes(include="number").columns.to_list()
    categorical = train.select_dtypes(include="category").columns.to_list()
    features = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ], sparse_threshold=1.0)
    pipeline = make_pipeline(features, LogisticRegression(**LOGISTIC_PARAMETERS))
    train_margin = np.empty(len(train), dtype=np.float32)
    split = StratifiedKFold(LOGISTIC_INNER_FOLDS, shuffle=True, random_state=SEED)
    for fit, hold in split.split(train, labels):
        model = clone(pipeline).fit(train.iloc[fit], labels[fit])
        train_margin[hold] = model.decision_function(train.iloc[hold])

    model = pipeline.fit(train, labels)
    dump(model, model_path)
    return (
        train_margin,
        model.decision_function(held).astype(np.float32),
        model.decision_function(test).astype(np.float32),
    )


def fit_fold(train, test, encoded, names, labels, folds, fold, classifier, models, logistic_margin=False):
    fit = np.flatnonzero(folds != fold)
    hold = np.flatnonzero(folds == fold)
    test_indices = len(train) + np.arange(len(test))
    fit_rates, apply_rates = cross_fitted_rates(
        *encoded, labels, fit, np.r_[hold, test_indices], smoothing=SMOOTHING, inner_folds=INNER_FOLDS, seed=fold,
    )
    train_raw, held_raw = train.iloc[fit], train.iloc[hold]
    train_margin = held_margin = test_margin = None
    if logistic_margin:
        train_margin, held_margin, test_margin = logistic_margins(
            train_raw, labels[fit], held_raw, test, models / f"fold_{fold}_logistic.joblib",
        )
    model = clone(classifier).fit(add_encodings(train_raw, fit_rates, names), labels[fit], base_margin=train_margin)
    held = add_encodings(held_raw, apply_rates[:len(hold)], names)
    test_features = add_encodings(test, apply_rates[len(hold):], names)
    validation = probabilities(model.predict_proba(held, base_margin=held_margin)[:, 1], len(hold), f"Fold {fold} OOF")
    test_prediction = probabilities(
        model.predict_proba(test_features, base_margin=test_margin)[:, 1], len(test), f"Fold {fold} test",
    )
    auc = float(roc_auc_score(labels[hold], validation))
    score = {"fold": fold, "rows": len(hold), "auc": auc}
    if held_margin is not None:
        score["logistic_auc"] = float(roc_auc_score(labels[hold], held_margin))
    model.save_model(models / f"fold_{fold}.ubj")
    print(f"fold {fold + 1}/{FOLD_COUNT}: AUC {auc:.9f}", flush=True)
    return hold, validation, test_prediction, score


def train_member(data_dir, fold_path, output, rounds, threads, jobs, logistic_margin=False):
    train, test, labels, train_ids, test_ids, sample_ids, folds = load_inputs(data_dir, fold_path)
    train, test, encoded, numeric = prepare_features(train, test)
    names = [f"te_{column}" for column in numeric]
    parameters = dict(
        objective="binary:logistic", learning_rate=0.05, max_depth=3, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, n_estimators=rounds,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=64, random_state=0, n_jobs=threads,
    )
    classifier = XGBClassifier(**parameters)
    models = output / "models"
    models.mkdir()
    oof = np.full(len(train), np.nan)
    test_by_fold = np.empty((FOLD_COUNT, len(test)))
    scores = []
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [
            pool.submit(fit_fold, train, test, encoded, names, labels, folds, fold, classifier, models, logistic_margin)
            for fold in range(FOLD_COUNT)
        ]
        for fold, task in enumerate(tasks):
            hold, validation, test_prediction, score = task.result()
            oof[hold] = validation
            test_by_fold[fold] = test_prediction
            scores.append(score)
    probabilities(oof, len(train), "Complete OOF")
    test_rate = probabilities(test_by_fold.mean(axis=0), len(test), "Mean test")
    pd.DataFrame({"attrition": test_rate}, index=test_ids).loc[sample_ids].to_csv(output / "submission.csv")
    np.savez_compressed(output / "oof.npz", id=train_ids.to_numpy(), y=labels, fold=folds, attrition=oof)
    np.savez_compressed(output / "test.npz", id=test_ids.to_numpy(), attrition=test_rate, by_fold=test_by_fold)
    report = {
        "oof_auc": float(roc_auc_score(labels, oof)), "folds": scores,
        "train_rows": len(train), "test_rows": len(test), "model_parameters": parameters,
        "target_encoding": {"inner_folds": INNER_FOLDS, "smoothing": SMOOTHING, "features": numeric},
        "versions": {package: importlib.metadata.version(package) for package in ("xgboost", "pandas", "scikit-learn")},
        "input_sha256": {
            **{key: file_hash(data_dir / f"{key}.csv") for key in ("train", "test", "sample_submission")},
            "folds": file_hash(fold_path),
        },
    }
    if logistic_margin:
        report["logistic_margin"] = {
            "parameters": LOGISTIC_PARAMETERS, "inner_folds": LOGISTIC_INNER_FOLDS, "seed": SEED,
            "scaled_numeric": numeric,
            "one_hot_categorical": train.select_dtypes(include="category").columns.to_list(),
        }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path, default=ROOT / "artifacts/folds/stratified5_seed42.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--logistic-margin", action="store_true", help="Use cross-fitted raw-feature logistic log odds")
    args = parser.parse_args()
    if min(args.rounds, args.threads) < 1 or not 1 <= args.jobs <= FOLD_COUNT:
        parser.error("Use positive rounds and threads, and one to five simultaneous folds.")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as scratch:
        run = Path(scratch) / "run"
        run.mkdir()
        report = train_member(args.data_dir, args.folds, run, args.rounds, args.threads, args.jobs, args.logistic_margin)
        run.rename(output)
    print(f"OOF AUC: {report['oof_auc']:.9f}", flush=True)
    print(f"Submission: {output / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
