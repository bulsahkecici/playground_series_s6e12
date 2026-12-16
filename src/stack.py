"""Fit and compare S6E12 stacks using archived or outer-isolated predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit, ndtri
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from baseline import clean_references, default_members
from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, TARGET_AUC, checked, file_hash, id_hash, load_inputs,
    package_versions, paired_metrics, positions, read_predictions, reference_paths,
    write_json, write_run,
)


C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)
STEPS = (0.10, 0.05, 0.025)
DEFAULT_WEIGHTS = {"gentf": 0.60, "lightgbm": 0.225, "catboost": 0.075, "realmlp": 0.10}
METHODS = ("logit", "normal", "hill", "simple")


def load_members(members, inputs):
    train, test, report = [], [], []
    for member in members:
        oof_path = Path(member["oof"])
        test_path = Path(member["test"]) if member.get("test") else None
        key = member.get("key", "attrition")
        train.append(read_predictions(oof_path, inputs.ids, y=inputs.y, folds=inputs.folds, key=key))
        test_available = test_path is not None and test_path.is_file()
        if test_available:
            test.append(read_predictions(test_path, inputs.sample_ids, key=key))
        report.append(dict(name=member["name"], key=key, oof=str(oof_path), oof_sha256=file_hash(oof_path),
                           test=str(test_path) if test_available else None,
                           test_sha256=file_hash(test_path) if test_available else None))
    names = [column for member, scores in zip(members, train, strict=True)
             for column in ([member["name"]] if scores.ndim == 1 else
                            [f'{member["name"]}:{index}' for index in range(scores.shape[1])])]
    return np.column_stack(train), np.column_stack(test) if len(test) == len(train) else None, names, report


def strict_matrices(members, inputs, seed, fold):
    fit, cal, hold = inputs.split(seed, fold, calibration=True)
    eval_ids = np.r_[inputs.ids[cal], inputs.ids[hold]]
    cal_values, held_values, reports = [], [], []
    for member in members:
        directory = Path(member["calibration"]) / f"fold{fold}"
        path = directory / "predictions.npz"
        metrics = json.loads((directory / "metrics.json").read_text())
        if metrics["input_sha256"] != inputs.hashes or metrics["fold_seed"] != seed or metrics["fold"] != fold:
            raise ValueError(f"{directory}: mismatched inputs or split")
        if (
            metrics["kind"] != "calibration" or metrics["base_fit_id_sha256"] != id_hash(inputs.ids[fit])
            or metrics["calibration_id_sha256"] != id_hash(inputs.ids[cal])
            or metrics["labeled_fit_y_sha256"] != id_hash(inputs.y[fit])
        ):
            raise ValueError(f"{directory}: membership differs from the isolated split")
        if "epochs_completed" in metrics and metrics["epochs_completed"] != metrics["settings"]["epochs"]:
            raise ValueError(f"{directory}: incomplete fixed GenTF schedule")
        if metrics["output_sha256"] != file_hash(path):
            raise ValueError(f"{directory}: prediction hash mismatch")
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["base_fit_id"], inputs.ids[fit])
            order = positions(archive["id"], eval_ids, path)
            key = member.get("key", "attrition")
            values = checked(archive[key][order], len(eval_ids), path, probability=key == "attrition")
        cal_values.append(values[:len(cal)])
        held_values.append(values[len(cal):])
        reports.append(dict(member=member["name"], predictions_sha256=metrics["output_sha256"],
                            base_fit_id_sha256=metrics["base_fit_id_sha256"],
                            calibration_id_sha256=metrics["calibration_id_sha256"]))
    return np.column_stack(cal_values), np.column_stack(held_values), cal, hold, reports


class RankTransform:
    """Rank against the fitting distribution, with midpoint ranks for ties."""

    def fit(self, x):
        self.columns = np.sort(x, axis=0)
        return self

    def transform(self, x):
        ranks = np.empty(x.shape, dtype=np.float64)
        n = len(self.columns)
        for i, values in enumerate(self.columns.T):
            lo = np.searchsorted(values, x[:, i], side="left")
            hi = np.searchsorted(values, x[:, i], side="right")
            ranks[:, i] = (lo + hi) / (2 * n)
        return ndtri(ranks.clip(0.5 / n, 1 - 0.5 / n))


def transform_pair(x, other, method, probability_columns):
    if method != "logit":
        rank = RankTransform().fit(x)
        return rank.transform(x), rank.transform(other)
    fit, apply = x.copy(), other.copy()
    for values in (fit, apply):
        values[:, probability_columns] = logit(values[:, probability_columns].clip(1e-12, 1 - 1e-12))
    return fit, apply


def inner_data(x, y, method, seed, probability_columns):
    splits = StratifiedKFold(5, shuffle=True, random_state=seed)
    for train, hold in splits.split(x, y):
        fit, apply = transform_pair(x[train], x[hold], method, probability_columns)
        if method in ("logit", "normal"):
            scale = StandardScaler().fit(fit)
            fit, apply = scale.transform(fit), scale.transform(apply)
        yield fit, y[train], apply, y[hold]


def logistic(c, x, y):
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=500, tol=1e-9)
    return model.fit(x, y)


def fit_logistic(x, y, other, method, seed, probability_columns, c=None):
    inner_scores = None
    if c is None:
        totals = np.zeros(len(C_GRID))
        for fit, labels, held, held_y in inner_data(x, y, method, seed, probability_columns):
            for i, candidate in enumerate(C_GRID):
                model = logistic(candidate, fit, labels)
                totals[i] += roc_auc_score(held_y, model.decision_function(held)) / 5
        c = C_GRID[int(totals.argmax())]
        inner_scores = dict(zip(map(str, C_GRID), totals.tolist(), strict=True))
    fit, apply = transform_pair(x, other, method, probability_columns)
    scale = StandardScaler().fit(fit)
    model = logistic(c, scale.transform(fit), y)
    standardized = model.coef_[0]
    weights = standardized / scale.scale_
    return model.predict_proba(scale.transform(apply))[:, 1], dict(
        c=c, inner_auc=inner_scores, weights=weights.tolist(), standardized_weights=standardized.tolist(),
        intercept=float(model.intercept_[0] - weights @ scale.mean_),
    )


def optimize_weights(blocks, initial, *, gentf_floor=0.0):
    """Block AUC objective with deterministic coordinate transfers on the simplex."""
    weights = initial.copy()

    def score(candidate):
        return float(np.mean([roc_auc_score(labels, matrix @ candidate) for matrix, labels in blocks]))

    best = score(weights)
    for step in STEPS:
        while True:
            best_move = None
            best_delta = best
            for source in range(len(weights)):
                floor = gentf_floor if source == 0 else 0
                if weights[source] - floor < step - 1e-12:
                    continue
                for dest in range(len(weights)):
                    if dest == source:
                        continue
                    candidate = weights.copy()
                    candidate[source] -= step
                    candidate[dest] += step
                    if (value := score(candidate)) > best_delta + 1e-12:
                        best_move, best_delta = candidate, value
            if best_move is None:
                break
            weights, best = best_move, best_delta
    weights = np.maximum(weights, 0)
    return weights / weights.sum(), best


def fit_hill(x, y, other, seed, initial, *, gentf_floor):
    blocks = [(held, labels) for _, _, held, labels in inner_data(x, y, "hill", seed, [])]
    weights, inner_auc = optimize_weights(blocks, initial, gentf_floor=gentf_floor)
    rank = RankTransform().fit(x)
    return expit(rank.transform(other) @ weights), dict(weights=weights.tolist(), inner_auc=inner_auc)


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    inputs = load_inputs(args.data_dir, args.folds)
    members = json.loads(args.members.read_text()) if args.members else default_members(args.seed)
    if not members or len({member["name"] for member in members}) != len(members):
        raise ValueError("Expected a nonempty list of uniquely named members")
    if any(":" in member["name"] or member.get("key", "attrition") not in
           ("attrition", "log_odds", "field_llr") for member in members):
        raise ValueError("Use a member name without a colon and a supported prediction key")
    train, test, names, member_report = load_members(members, inputs)
    if args.mode == "strict" and test is None:
        raise ValueError("Strict candidate needs test predictions for every member")
    shape = train.shape[1]
    probability_columns = np.array([
        i for i, name in enumerate(names)
        if next(member for member in members if member["name"] == name.split(":")[0]).get("key", "attrition") == "attrition"
    ], dtype=int)
    methods = args.method or (METHODS if shape == len(members) else ("logit",))
    if "simple" in methods and (shape > 4 or names[0] != "gentf"):
        raise ValueError("Simple blend requires GenTF first and up to four scalar members")
    initial = np.array([DEFAULT_WEIGHTS.get(name, 0) for name in names], dtype=float)
    if initial.sum() == 0:
        initial.fill(1 / shape)
    initial /= initial.sum()
    ref_path, second_path = reference_paths(args.seed)
    historical_reference = read_predictions(ref_path, inputs.ids, y=inputs.y, folds=inputs.folds)
    if args.mode == "strict":
        reference, second, baseline_sources = clean_references(inputs, args.seed)
    else:
        reference = historical_reference
        second = read_predictions(second_path, inputs.ids, y=inputs.y, folds=inputs.folds)
        baseline_sources = None
    scores = {method: np.full(len(train), np.nan) for method in methods}
    fits = {method: [] for method in methods}
    with threadpool_limits(limits=1):
        for fold in FOLDS:
            if args.mode == "strict":
                x, other, fit, hold, provenance = strict_matrices(members, inputs, args.seed, fold)
            else:
                fit, _, hold = inputs.split(args.seed, fold)
                x, other, provenance = train[fit], train[hold], None
            for method in methods:
                if method in ("logit", "normal"):
                    pred, settings = fit_logistic(x, inputs.y[fit], other, method, args.seed * 100 + fold,
                                                  probability_columns)
                else:
                    floor = 0.5 if method == "simple" else 0.0
                    start = initial.copy()
                    if floor and start[0] < floor:
                        start[1:] *= (1 - floor) / start[1:].sum()
                        start[0] = floor
                    pred, settings = fit_hill(x, inputs.y[fit], other, args.seed * 100 + fold, start,
                                               gentf_floor=floor)
                scores[method][hold] = pred
                fits[method].append(dict(fold=fold, settings=settings, provenance=provenance))
                print(f"seed {args.seed}, fold {fold}, {method}: {roc_auc_score(inputs.y[hold], pred):.9f}", flush=True)
        summary = {}
        for method, oof in scores.items():
            final, settings = None, None
            if test is not None:
                if method in ("logit", "normal"):
                    c = float(np.median([item["settings"]["c"] for item in fits[method]]))
                    final, settings = fit_logistic(train, inputs.y, test, method, args.seed, probability_columns, c)
                else:
                    floor = 0.5 if method == "simple" else 0.0
                    start = np.mean([item["settings"]["weights"] for item in fits[method]], axis=0)
                    final, settings = fit_hill(train, inputs.y, test, args.seed, start, gentf_floor=floor)
            result = paired_metrics(inputs.y, inputs.folds, oof, reference)
            marginal, control_sha256 = None, None
            if args.control_run:
                directory = args.control_run / method
                control = json.loads((directory / "metrics.json").read_text())
                path = directory / "oof.npz"
                control_sha256 = file_hash(path)
                if (control["fold_seed"], control["input_sha256"], control["mode"],
                    control["output_sha256"]["oof.npz"]) != (args.seed, inputs.hashes, args.mode, control_sha256):
                    raise ValueError(f"{directory}: incompatible member ablation control")
                control_scores = read_predictions(path, inputs.ids, y=inputs.y, folds=inputs.folds)
                marginal = paired_metrics(inputs.y, inputs.folds, oof, control_scores)
            report = dict(
                **result, fold_seed=args.seed, mode=args.mode, eligible_for_final=args.mode == "strict",
                method=method, members=member_report, columns=names,
                marginal_member=marginal, control_oof_sha256=control_sha256,
                archived_reference_sha256=file_hash(ref_path), archived_second_reference_sha256=file_hash(second_path),
                baseline_sources=baseline_sources,
                paired_with_archived_reference=paired_metrics(inputs.y, inputs.folds, oof, historical_reference),
                paired_with_second=paired_metrics(inputs.y, inputs.folds, oof, second),
                target_reached=result["oof_auc"] >= TARGET_AUC, fold_settings=fits[method],
                test_settings=settings, test_available=final is not None,
                versions=package_versions("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"),
            )
            write_run(args.output_dir / method, inputs, oof, final, report)
            summary[method] = {key: result[key] for key in ("oof_auc", "delta", "folds_better", "passes")}
        write_json(args.output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--mode", choices=("screen", "strict"), required=True)
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--members", type=Path, help="JSON list of named oof, test and calibration paths")
    parser.add_argument("--control-run", type=Path, help="Parent directory of the matched stack ablation control")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.folds = args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv"
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
