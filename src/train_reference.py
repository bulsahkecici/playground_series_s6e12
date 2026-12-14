"""Train the S6E12 LightGBM reference or original-data ablation."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from compare_pipelines import (
    ROOT,
    SEED,
    SMOOTHING,
    add_encodings,
    categorical_frame,
    cross_fitted_rates,
    encode_keys,
    target_rates,
    tree,
)


LEAVES = 15
ROUNDS = 450
FOLD_COUNT = 5
HIERARCHICAL_SMOOTHING = {"monthly_income": (50, 25, 12), "overtime_hours_per_week": (45, 25, 16)}
ENGAGEMENT_PAIR = "pair_floor_engagement_score__performance_rating"
WLB_INPUTS = ["overtime_hours_per_week", "burnout_score", "commute_minutes"]
WLB_TARGET = "work_life_balance_score"
WLB_RESIDUAL = "work_life_balance_residual"


def unique_ids(frame, source):
    ids = pd.Index(frame["id"])
    if ids.hasnans or not ids.is_unique:
        raise ValueError(f"{source} must contain unique, nonmissing ids.")
    return ids


def load_inputs(data_dir, fold_path):
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    saved_folds = pd.read_csv(fold_path)
    train_ids = unique_ids(train, "train.csv")
    test_ids = unique_ids(test, "test.csv")
    sample_ids = unique_ids(sample, "sample_submission.csv")
    fold_ids = unique_ids(saved_folds, fold_path.name)
    if train_ids.isin(test_ids).any():
        raise ValueError("Train and test ids must be disjoint.")
    if list(sample) != ["id", "attrition"] or len(sample) != len(test) or not sample_ids.isin(test_ids).all():
        raise ValueError("The sample submission must contain id, attrition and cover every test id.")
    if len(saved_folds) != len(train) or not train_ids.isin(fold_ids).all():
        raise ValueError("The saved folds must cover every train id exactly once.")
    if not train["attrition"].isin(["Yes", "No"]).all():
        raise ValueError("Expected Yes and No attrition labels.")
    folds = saved_folds.set_index("id").loc[train_ids, "fold"].to_numpy()
    if set(folds) != set(range(FOLD_COUNT)):
        raise ValueError(f"Expected fold numbers 0 through {FOLD_COUNT - 1}.")
    y = train["attrition"].eq("Yes").to_numpy(dtype=np.int8)
    for fold in range(FOLD_COUNT):
        hold = folds == fold
        if np.unique(y[hold]).size != 2 or np.bincount(y[~hold], minlength=2).min() < 4:
            raise ValueError(f"Fold {fold} needs both labels and four inner-fold examples per class.")
    x = train.drop(columns=["id", "attrition"])
    xt = test.drop(columns="id")
    if not x.columns.equals(xt.columns):
        raise ValueError("The train and test feature columns differ.")
    return x, xt, y, train_ids, test_ids, sample_ids, folds.astype(np.int8)


def probabilities(values, expected_rows, source):
    if values.shape != (expected_rows,) or not np.isfinite(values).all():
        raise ValueError(f"{source} has an unexpected shape or non-finite probabilities.")
    if ((values < 0) | (values > 1)).any():
        raise ValueError(f"{source} has probabilities outside [0, 1].")
    return values


def add_external_rates(x, xt, source_path):
    source = pd.read_csv(source_path)
    if "attrition" not in source or not source["attrition"].isin(["Yes", "No"]).all():
        raise ValueError("The external data must contain Yes and No attrition labels.")
    features = source.drop(columns=["employee_id", "attrition"], errors="ignore")
    if set(features) != set(x):
        raise ValueError("The external feature schema must match the competition data.")

    n_competition = len(x) + len(xt)
    combined = pd.concat([x, xt, features[x.columns]], ignore_index=True)
    row_hash = pd.util.hash_pandas_object(combined, index=False)
    keep = ~row_hash.iloc[n_competition:].isin(row_hash.iloc[:n_competition])
    source_indices = np.flatnonzero(keep.to_numpy()) + n_competition
    labels = np.zeros(len(combined), dtype=np.int8)
    labels[n_competition:] = source["attrition"].eq("Yes")
    if np.unique(labels[source_indices]).size != 2:
        raise ValueError("Non-overlapping external rows must contain both classes.")

    rates = target_rates(
        *encode_keys(combined), labels, source_indices, np.arange(n_competition),
    )
    names = [f"external_te_{column}" for column in x]
    stats = {
        "rows": len(source),
        "excluded_overlap_rows": int((~keep).sum()),
        "rows_used": len(source_indices),
        "positive_rate": float(labels[source_indices].mean()),
        "smoothing": SMOOTHING,
    }
    return add_encodings(x, rates[:len(x)], names), add_encodings(xt, rates[len(x):], names), stats


def tree_probabilities(model, features, offset, rounds=None):
    if offset is None:
        return model.predict_proba(features, num_iteration=rounds)[:, 1]
    raw = model.predict(features, raw_score=True, num_iteration=rounds)
    return expit(offset + raw)


def income_overtime_hierarchies(keys, encoded):
    codes, sizes = encoded
    hierarchies = {}
    for name, smoothing in HIERARCHICAL_SMOOTHING.items():
        column = keys.columns.get_loc(name)
        values = keys[name].to_numpy(dtype=float)
        if name == "monthly_income":
            coarse = np.floor(values / 1000)
            mid = np.where(values >= 10_000, np.floor(values / 100) + 100_000, np.floor(values / 10))
        else:
            ticks = np.rint(values * 10)
            coarse, mid = np.floor(ticks / 10), np.floor(ticks / 5)

        exact_codes = codes[:, column]
        mid_codes, mid_levels = pd.factorize(mid, use_na_sentinel=False)
        coarse_codes, _ = pd.factorize(coarse, use_na_sentinel=False)
        value_to_mid = np.empty(sizes[column], dtype=np.int32)
        mid_to_coarse = np.empty(len(mid_levels), dtype=np.int32)
        value_to_mid[exact_codes] = mid_codes
        mid_to_coarse[mid_codes] = coarse_codes
        if not np.array_equal(value_to_mid[exact_codes], mid_codes) or not np.array_equal(
            mid_to_coarse[mid_codes], coarse_codes,
        ):
            raise ValueError(f"Target encoding groups for {name} must have one parent each.")
        hierarchies[column] = (value_to_mid, mid_to_coarse, smoothing)
    return hierarchies


def work_life_balance_residual(fit, hold, test):
    model = LinearRegression().fit(fit[WLB_INPUTS], fit[WLB_TARGET])
    features = [
        frame.assign(**{WLB_RESIDUAL: frame[WLB_TARGET] - model.predict(frame[WLB_INPUTS]).clip(1, 10)})
        for frame in (fit, hold, test)
    ]
    coefficients = dict(zip(WLB_INPUTS, model.coef_.tolist()))
    return features, {"intercept": float(model.intercept_), "coefficients": coefficients}


def train_fold(
    x, xt, encoded, names, y, folds, fold, base_model, checkpoints, model_dir,
    spline_offset, hierarchies, wlb_residual=False,
):
    fit = np.flatnonzero(folds != fold)
    hold = np.flatnonzero(folds == fold)
    apply_to = np.concatenate([hold, len(x) + np.arange(len(xt))])
    train_rates, eval_rates = cross_fitted_rates(*encoded, y, fit, apply_to, hierarchies=hierarchies)
    x_fit, x_hold, x_test = x.iloc[fit], x.iloc[hold], xt
    fit_offset = hold_offset = test_offset = None
    if spline_offset:
        from spline_offset import spline_offsets

        fit_offset, hold_offset, test_offset = spline_offsets(
            x_fit, y[fit], x_hold, xt, model_dir / f"fold_{fold}_spline.joblib",
        )
    if wlb_residual:
        (x_fit, x_hold, x_test), residual_model = work_life_balance_residual(x_fit, x_hold, x_test)
    x_fit = add_encodings(x_fit, train_rates, names)
    model = clone(base_model).fit(x_fit, y[fit], init_score=fit_offset)
    x_hold = add_encodings(x_hold, eval_rates[:len(hold)], names)
    hold_pred = probabilities(tree_probabilities(model, x_hold, hold_offset), len(hold), f"Fold {fold} OOF")
    checkpoint_pred = {
        n: probabilities(tree_probabilities(model, x_hold, hold_offset, n), len(hold), f"Fold {fold}, {n} rounds")
        for n in checkpoints
    }
    x_test = add_encodings(x_test, eval_rates[len(hold):], names)
    test_pred = probabilities(tree_probabilities(model, x_test, test_offset), len(xt), f"Fold {fold} test")
    model.booster_.save_model(str(model_dir / f"fold_{fold}.txt"))
    auc = float(roc_auc_score(y[hold], hold_pred))
    print(f"fold {fold + 1}/{FOLD_COUNT}: AUC {auc:.9f}", flush=True)
    score = {"fold": fold, "rows": len(hold), "auc": auc}
    if hold_offset is not None:
        score["spline_auc"] = float(roc_auc_score(y[hold], hold_offset))
    if wlb_residual:
        score["work_life_balance_residual"] = residual_model
    return hold, hold_pred, checkpoint_pred, test_pred, score


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_reference(
    data_dir, fold_path, output, base_model, jobs, external_data=None, checkpoints=(), target_pairs=(),
    spline_offset=False, hierarchical_te=False, engagement_performance_te=False, wlb_residual=False,
):
    input_files = {
        "train": data_dir / "train.csv",
        "test": data_dir / "test.csv",
        "sample_submission": data_dir / "sample_submission.csv",
        "folds": fold_path,
    }
    if external_data is not None:
        input_files["external_data"] = external_data
    input_hashes = {name: file_hash(path) for name, path in input_files.items()}
    x, xt, y, train_ids, test_ids, sample_ids, folds = load_inputs(data_dir, fold_path)
    # Factorization only assigns shared value keys. Each fold estimates its rates from its own labels.
    keys = pd.concat([x, xt], ignore_index=True)
    for left, right in target_pairs:
        if left == right or not {left, right}.issubset(x.columns):
            raise ValueError(f"Expected two distinct model features, got {left!r} and {right!r}.")
        name = f"pair_{left}__{right}"
        if name in keys:
            raise ValueError(f"Duplicate target encoding key {name!r}.")
        keys[name] = pd.factorize(pd.MultiIndex.from_frame(keys[[left, right]]))[0]
    if engagement_performance_te:
        pair = pd.MultiIndex.from_arrays([np.floor(keys["engagement_score"]), keys["performance_rating"]])
        keys[ENGAGEMENT_PAIR] = pd.factorize(pair, use_na_sentinel=False)[0]
    names = [f"te_{column}" for column in keys]
    encoded = encode_keys(keys)
    hierarchies = income_overtime_hierarchies(keys, encoded) if hierarchical_te else None
    del keys
    external_stats = None
    if external_data is not None:
        x, xt, external_stats = add_external_rates(x, xt, external_data)
    x, xt = categorical_frame(x), categorical_frame(xt)
    model_dir = output / "models"
    model_dir.mkdir()
    oof = np.full(len(x), np.nan)
    checkpoint_oof = {n: np.full(len(x), np.nan) for n in checkpoints}
    test_by_fold = np.empty((FOLD_COUNT, len(xt)))
    scores = []
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [
            executor.submit(
                train_fold, x, xt, encoded, names, y, folds, fold, base_model, checkpoints, model_dir, spline_offset,
                hierarchies, wlb_residual,
            )
            for fold in range(FOLD_COUNT)
        ]
        for fold, future in enumerate(futures):
            hold, hold_pred, checkpoint_pred, test_pred, score = future.result()
            oof[hold] = hold_pred
            for n, scores_at_n in checkpoint_pred.items():
                checkpoint_oof[n][hold] = scores_at_n
            test_by_fold[fold] = test_pred
            scores.append(score)

    probabilities(oof, len(x), "Complete OOF")
    test_pred = probabilities(test_by_fold.mean(axis=0), len(xt), "Mean test")
    submission = pd.DataFrame({"attrition": test_pred}, index=test_ids).loc[sample_ids]
    submission.to_csv(output / "submission.csv", index=True)
    np.savez_compressed(
        output / "oof.npz", id=train_ids.to_numpy(), y=y, fold=folds, attrition=oof,
        **{f"attrition_{n}": values for n, values in checkpoint_oof.items()},
    )
    np.savez_compressed(output / "test.npz", id=test_ids.to_numpy(), attrition=test_pred, by_fold=test_by_fold)

    report = {
        "oof_auc": float(roc_auc_score(y, oof)),
        "folds": scores,
        "train_rows": len(x),
        "test_rows": len(xt),
        "features": x.columns.to_list(),
        "target_encoding": {"inner_folds": 4, "seed": SEED, "smoothing": SMOOTHING, "features": names},
        "model_parameters": base_model.get_params(),
        "versions": {
            "python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in
               ("joblib", "lightgbm", "numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl")},
        },
        "input_sha256": input_hashes,
    }
    if external_stats is not None:
        report["external_target_encoding"] = external_stats
    if spline_offset:
        report["spline_offset"] = {"inner_folds": 4, "seed": SEED}
    if wlb_residual:
        report["work_life_balance_residual"] = {"fit_scope": "outer training rows", "clip": [1, 10]}
    if hierarchical_te:
        report["target_encoding"]["hierarchical_smoothing"] = HIERARCHICAL_SMOOTHING
    if checkpoint_oof:
        report["checkpoints"] = {
            n: {
                "oof_auc": float(roc_auc_score(y, values)),
                "fold_auc": [
                    float(roc_auc_score(y[folds == fold], values[folds == fold]))
                    for fold in range(FOLD_COUNT)
                ],
            }
            for n, values in checkpoint_oof.items()
        }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path, default=ROOT / "artifacts/folds/stratified5_seed42.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/runs/reference")
    parser.add_argument("--threads", type=int, default=4, help="LightGBM threads per fold")
    parser.add_argument("--jobs", type=int, default=2, help="Folds trained concurrently")
    parser.add_argument("--external-data", type=Path, help="Add smoothed rates learned from this original-data CSV")
    parser.add_argument(
        "--pair-te", nargs=2, action="append", default=[], metavar=("LEFT", "RIGHT"),
        help="Add an exact interaction key to fold-contained target encoding",
    )
    parser.add_argument("--hierarchical-te", action="store_true", help="Use hierarchical rates for income and overtime")
    parser.add_argument(
        "--engagement-performance-te", action="store_true",
        help="Add target encoding for whole-number engagement by performance rating",
    )
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="Boosting rounds for the saved model and submission")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[], help="Earlier boosting rounds scored on OOF")
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--leaves", type=int, default=LEAVES)
    parser.add_argument("--min-leaf-rows", type=int, default=100)
    parser.add_argument("--spline-offset", action="store_true", help="Start from cross-fitted spline log-odds")
    parser.add_argument("--wlb-residual", action="store_true", help="Add an outer-fit work-life balance residual")
    args = parser.parse_args()
    if args.threads < 1 or not 1 <= args.jobs <= FOLD_COUNT:
        parser.error(f"use a positive thread count and between one and {FOLD_COUNT} jobs")
    if args.rounds < 1 or any(not 1 <= n < args.rounds for n in args.checkpoints):
        parser.error("use positive boosting rounds and checkpoints below --rounds")
    if not 0 < args.learning_rate <= 1 or args.leaves < 2 or args.min_leaf_rows < 1:
        parser.error("use a learning rate in (0, 1], at least two leaves, and a positive minimum leaf size")
    base_model = tree(
        args.leaves, args.rounds, args.threads, learning_rate=args.learning_rate, min_child_samples=args.min_leaf_rows,
    )

    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        report = train_reference(
            args.data_dir, args.folds, staging, base_model, args.jobs,
            external_data=args.external_data,
            checkpoints=sorted(set(args.checkpoints)),
            target_pairs=args.pair_te,
            spline_offset=args.spline_offset,
            hierarchical_te=args.hierarchical_te,
            engagement_performance_te=args.engagement_performance_te,
            wlb_residual=args.wlb_residual,
        )
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"OOF AUC: {report['oof_auc']:.9f}", flush=True)
    print(f"Submission: {output / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
