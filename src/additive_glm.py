"""Evaluate a regularized exact-value and pair-interaction GLM on the saved folds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from baseline import clean_references, normal
from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, file_hash, id_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, write_json, write_npz, write_run,
)


SETTINGS = dict(
    spline_knots=13, pair_bins=8, interaction_pairs=32, spline_precision=4.0,
    exact_precision=40.0, category_precision=10.0, pair_precision=80.0,
    min_pair_support=20, blend_weight=0.10, smooth_pair_knots=9,
)


def fit_fields(frame):
    fields = []
    for name, column in frame.items():
        numeric = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        values = column.to_numpy()
        levels = pd.Index(np.unique(values))
        continuous = numeric and len(levels) > SETTINGS["pair_bins"]
        knots = cuts = None
        if continuous:
            knots = np.unique(np.quantile(values, np.linspace(0, 1, SETTINGS["spline_knots"])))
            cuts = np.unique(np.quantile(values, np.linspace(0, 1, SETTINGS["pair_bins"] + 1)[1:-1]))
            cuts = cuts[(cuts > values.min()) & (cuts < values.max())]
        fields.append((name, levels, knots, cuts))
    return fields


def spline_components(values, knots):
    upper = np.searchsorted(knots, values, side="right").clip(1, len(knots) - 1)
    lower = upper - 1
    fraction = ((values - knots[lower]) / (knots[upper] - knots[lower])).clip(0, 1)
    return (lower, upper), (1.0 - fraction, fraction), len(knots)


def encode(frame, fields):
    codes, widths, blocks = [], [], []
    for name, levels, knots, cuts in fields:
        values = frame[name].to_numpy()
        exact = levels.get_indexer(values).astype(np.int32)
        exact[exact == -1] = len(levels)
        bins = exact
        width = len(levels) + 1
        precision = SETTINGS["category_precision"]
        if knots is not None:
            bins = np.searchsorted(cuts, values, side="right").astype(np.int32)
            width = len(cuts) + 1
            blocks.append((*spline_components(values, knots), SETTINGS["spline_precision"]))
            precision = SETTINGS["exact_precision"]
        blocks.append(((exact,), (1.0,), len(levels) + 1, precision))
        if name == "monthly_income":
            coarse = pd.Index(np.unique(levels.to_numpy() // 10))
            support = coarse.get_indexer(values // 10).astype(np.int32)
            support[support == -1] = len(coarse)
            blocks.append(((support,), (1.0,), len(coarse) + 1, precision))
        codes.append(bins)
        widths.append(width)
    return blocks, codes, widths


def pair_code(codes, widths, pair):
    left, right = pair
    return codes[left] * widths[right] + codes[right], widths[left] * widths[right]


def interaction_blocks(frame, fields, codes, widths, pairs, basis):
    if basis == "bins":
        return [((code,), (1.0,), width, SETTINGS["pair_precision"])
                for code, width in (pair_code(codes, widths, pair) for pair in pairs)]

    components = {}
    for field in sorted({index for pair in pairs for index in pair}):
        name, _, knots, _ = fields[field]
        if knots is None:
            components[field] = ((codes[field],), (1.0,), widths[field])
        else:
            selected = np.linspace(0, len(knots) - 1, SETTINGS["smooth_pair_knots"]).round().astype(int)
            components[field] = spline_components(frame[name].to_numpy(), knots[np.unique(selected)])

    blocks = []
    for left, right in pairs:
        left_codes, left_weights, left_width = components[left]
        right_codes, right_weights, right_width = components[right]
        columns, weights = [], []
        for column_a, weight_a in zip(left_codes, left_weights, strict=True):
            for column_b, weight_b in zip(right_codes, right_weights, strict=True):
                columns.append(column_a * right_width + column_b)
                weights.append(weight_a * weight_b)
        blocks.append((columns, weights, left_width * right_width, SETTINGS["pair_precision"]))
    return blocks


def design(blocks):
    rows = len(blocks[0][0][0])
    terms = sum(len(columns) for columns, *_ in blocks)
    indices = np.empty((rows, terms), dtype=np.int32)
    weights = np.empty((rows, terms), dtype=np.float64)
    penalty, diagonal = [], []
    offset = term = 0
    for columns, values, width, precision in blocks:
        squared = np.zeros(width)
        for index, value in zip(columns, values, strict=True):
            indices[:, term] = index + offset
            weights[:, term] = value
            squared += np.bincount(index, weights=np.square(value) if np.ndim(value) else None, minlength=width)
            term += 1
        penalty.extend([precision] * width)
        diagonal.extend(squared)
        offset += width
    row_ptr = np.arange(0, (rows + 1) * terms, terms, dtype=np.int32)
    matrix = csr_matrix((weights.ravel(), indices.ravel(), row_ptr), shape=(rows, offset))
    return matrix, np.asarray(penalty), np.asarray(diagonal)


def fit_logistic(matrix, labels, penalty, diagonal, initial=None):
    curvature = labels.mean() * (1.0 - labels.mean())
    scale = 1.0 / np.sqrt(np.r_[curvature * len(labels), curvature * diagonal + penalty])
    start = np.zeros_like(scale)
    start[0] = np.log(labels.mean() / (1.0 - labels.mean()))
    if initial is not None:
        start[:len(initial)] = initial
    transpose = matrix.T

    def objective(parameters):
        coefficient = parameters * scale
        values = matrix @ coefficient[1:] + coefficient[0]
        residual = expit(values) - labels
        regularized = coefficient[1:] * penalty
        loss = np.logaddexp(0.0, values).sum() - labels @ values + 0.5 * (coefficient[1:] @ regularized)
        gradient = np.r_[residual.sum(), transpose @ residual + regularized] * scale
        return loss, gradient

    result = minimize(objective, start / scale, method="L-BFGS-B", jac=True,
                      options=dict(maxiter=250, ftol=2e-11, gtol=5e-6, maxcor=15))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Non-finite logistic optimization result")
    report = dict(iterations=int(result.nit), converged=bool(result.success),
                  message=str(result.message), loss=float(result.fun / len(labels)),
                  scaled_gradient_max=float(np.abs(result.jac).max()))
    return result.x * scale, report


def select_pairs(codes, widths, residual, weights):
    ranked = []
    for left, _ in enumerate(codes):
        for right in range(left + 1, len(codes)):
            key, width = pair_code(codes, widths, (left, right))
            counts = np.bincount(key, minlength=width)
            total = np.bincount(key, weights=residual, minlength=width)
            curvature = np.bincount(key, weights=weights, minlength=width)
            supported = counts >= SETTINGS["min_pair_support"]
            gain = ((total[supported] ** 2 - curvature[supported]) /
                    (curvature[supported] + SETTINGS["pair_precision"])).sum()
            ranked.append((-float(gain), left, right))
    return [(left, right, -gain) for gain, left, right in sorted(ranked)[:SETTINGS["interaction_pairs"]] if gain < 0]


def predict(frame, fields, pairs, coefficients, basis):
    chunks = []
    for start in range(0, len(frame), 100_000):
        batch = frame.iloc[start:start + 100_000]
        blocks, codes, widths = encode(batch, fields)
        matrix, _, _ = design(blocks + interaction_blocks(batch, fields, codes, widths, pairs, basis))
        chunks.append(expit(matrix @ coefficients[1:] + coefficients[0]))
    return np.concatenate(chunks)


def train_one(train, labels, hold, test, basis):
    fields = fit_fields(train)
    blocks, codes, widths = encode(train, fields)
    matrix, penalty, diagonal = design(blocks)
    additive, first = fit_logistic(matrix, labels, penalty, diagonal)
    fitted = expit(matrix @ additive[1:] + additive[0])
    del matrix
    selected = select_pairs(codes, widths, labels - fitted, fitted * (1.0 - fitted))
    pairs = [(left, right) for left, right, _ in selected]
    matrix, penalty, diagonal = design(blocks + interaction_blocks(train, fields, codes, widths, pairs, basis))
    joint, second = fit_logistic(matrix, labels, penalty, diagonal, initial=additive)
    del matrix, blocks, codes
    report = dict(additive_optimizer=first, joint_optimizer=second,
                  interactions=[dict(left=fields[left][0], right=fields[right][0], score=score)
                                for left, right, score in selected])
    return predict(hold, fields, pairs, joint, basis), predict(test, fields, pairs, joint, basis), report


def fixed_blend(control, member):
    weight = SETTINGS["blend_weight"]
    return expit((1.0 - weight) * normal(control) + weight * normal(member))


def fit_fold(inputs, seed, fold, test, directory, metadata):
    fit, _, hold = inputs.split(seed, fold)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metrics.json"
    oof_path, test_path = directory / "oof.npz", directory / "test.npz"
    fingerprint = dict(metadata, fold=fold, fit_id_sha256=id_hash(inputs.ids[fit]),
                       fit_y_sha256=id_hash(inputs.y[fit]))
    if path.is_file():
        report = json.loads(path.read_text())
        if report["fingerprint"] != fingerprint or any(
            file_hash(current) != report["output_sha256"][current.name] for current in (oof_path, test_path)
        ):
            raise ValueError(f"{directory}: incompatible fold checkpoint")
    else:
        started = perf_counter()
        oof, forecast, settings = train_one(inputs.train.iloc[fit], inputs.y[fit], inputs.train.iloc[hold], test,
                                             metadata["settings"]["interaction_basis"])
        write_npz(oof_path, id=inputs.ids[hold], y=inputs.y[hold], fold=inputs.folds[hold], attrition=oof)
        write_npz(test_path, id=inputs.sample_ids, attrition=forecast)
        report = dict(fingerprint=fingerprint, details=settings, oof_auc=float(roc_auc_score(inputs.y[hold], oof)),
                      seconds=perf_counter() - started,
                      output_sha256={current.name: file_hash(current) for current in (oof_path, test_path)})
        write_json(path, report)
    print(f"Fold {fold}: AUC {report['oof_auc']:.9f} ({report['seconds']:.1f} seconds)", flush=True)
    return (hold, read_predictions(oof_path, inputs.ids[hold], y=inputs.y[hold], folds=inputs.folds[hold]),
            read_predictions(test_path, inputs.sample_ids), report)


def run(args):
    inputs = load_inputs(ROOT / "data", ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv", features=True)
    test = inputs.test.iloc[positions(inputs.test_ids, inputs.sample_ids, "test")]
    metadata = dict(model="additive_glm", fold_seed=args.seed, input_sha256=inputs.hashes,
                    source_sha256=file_hash(Path(__file__)), settings=dict(SETTINGS, interaction_basis=args.interaction_basis),
                    versions=package_versions("numpy", "scipy", "pandas", "scikit-learn"))
    oof = np.full(len(inputs.ids), np.nan)
    forecasts, reports = [], []
    for fold in FOLDS if args.fold is None else (args.fold,):
        hold, values, forecast, report = fit_fold(inputs, args.seed, fold, test, args.output_dir / f"fold{fold}", metadata)
        oof[hold] = values
        forecasts.append(forecast)
        reports.append(report)
    if args.fold is not None:
        return
    forecast = np.mean(forecasts, axis=0)
    _, control, baseline_sources = clean_references(inputs, args.seed)
    blend = np.empty(len(inputs.ids))
    for fold in FOLDS:
        held = inputs.folds == fold
        blend[held] = fixed_blend(control[held], oof[held])
    result = paired_metrics(inputs.y, inputs.folds, blend, control)
    metrics = dict(metadata, folds=reports, baseline_sources=baseline_sources,
                   standalone=paired_metrics(inputs.y, inputs.folds, oof, control), blend=result)
    write_run(args.output_dir, inputs, oof, forecast, metrics,
              oof_extra=dict(fixed_blend=blend), test_extra=dict(by_fold=np.column_stack(forecasts)))
    if args.seed == 42:
        control_path = RUNS / "final_fallback_verified/candidate1/test.npz"
        test_control = read_predictions(control_path, inputs.sample_ids)
        write_run(args.output_dir / "blend", inputs, blend, fixed_blend(test_control, forecast),
                  dict(metrics, member_oof_sha256=file_hash(args.output_dir / "oof.npz"),
                       control_test_sha256=file_hash(control_path)))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--interaction-basis", choices=("bins", "smooth"), default="bins")
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
