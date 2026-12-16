"""Train fixed S6E12 tabular members on saved folds, isolated splits, or all labels."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, atomic_write, checked, file_hash, id_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, reference_paths, write_json, write_npz, write_run,
)


CAT_ROUNDS = (5000, 7500, 10000)
TABM_SEEDS = (31, 32, 33)
TABM_EPOCHS = 10


def cat_frame(frame, large):
    categoricals = frame.select_dtypes(include=["object", "string", "category", "bool"]).columns
    result = frame.assign(**{name: frame[name].astype(str) for name in categoricals})
    names = list(categoricals)
    if large:
        numeric = frame.select_dtypes(include="number").columns
        copies = {f"{name}__exact_category": frame[name].astype(str) for name in numeric}
        result = result.assign(**copies)
        names.extend(copies)
    return result, names


def fit_catboost(args, fit_x, fit_y, evaluation, fingerprint):
    from catboost import CatBoostClassifier, Pool

    large = args.model == "catboost_large"
    fit_x, cats = cat_frame(fit_x, large)
    held, _ = cat_frame(evaluation, large)
    parameters = dict(
        depth=7, learning_rate=0.03 if large else 0.06, random_seed=42,
        loss_function="Logloss", thread_count=args.threads, task_type="CPU",
        use_best_model=False, allow_writing_files=False, verbose=False,
    )
    def train(pool, label, rounds):
        model = CatBoostClassifier(**dict(parameters, iterations=rounds))
        if large:
            folder = (args.output_dir / label).resolve()
            folder.mkdir(exist_ok=True)
            manifest = folder / "fingerprint.json"
            if manifest.is_file() and json.loads(manifest.read_text()) != fingerprint:
                raise ValueError(f"{folder}: CatBoost snapshot has a different fingerprint")
            write_json(manifest, fingerprint)
            model.set_params(allow_writing_files=True, train_dir=str(folder), verbose=500)
            model.fit(pool, save_snapshot=True, snapshot_file=str(folder / "training.cbsnapshot"), snapshot_interval=60)
        else:
            model.fit(pool)
        return model

    rounds = 650
    curves = None
    if large:
        curves = {value: [] for value in CAT_ROUNDS}
        split = StratifiedKFold(5, shuffle=True, random_state=args.seed * 100 + (args.fold or 0))
        for inner, (fit_rows, hold) in enumerate(split.split(fit_x, fit_y)):
            leaf = f"inner{inner}"
            result_path = args.output_dir / leaf / "auc.json"
            if result_path.is_file():
                record = json.loads(result_path.read_text())
                if record["fingerprint"] != fingerprint:
                    raise ValueError(f"{result_path}: inner fit has a different fingerprint")
                aucs = record["auc"]
            else:
                fit = Pool(fit_x.iloc[fit_rows], fit_y[fit_rows], cat_features=cats)
                inner_held = Pool(fit_x.iloc[hold], cat_features=cats)
                model = train(fit, leaf, CAT_ROUNDS[-1])
                aucs = {}
                for checkpoint in CAT_ROUNDS:
                    probability = model.predict_proba(inner_held, ntree_end=checkpoint)[:, 1]
                    aucs[str(checkpoint)] = float(roc_auc_score(fit_y[hold], probability))
                write_json(result_path, dict(fingerprint=fingerprint, auc=aucs))
            for checkpoint in CAT_ROUNDS:
                curves[checkpoint].append(aucs[str(checkpoint)])
            print(f"CatBoost inner fold {inner}: {aucs}", flush=True)
        rounds = max(CAT_ROUNDS, key=lambda value: np.mean(curves[value]))
    model = train(Pool(fit_x, fit_y, cat_features=cats), "outer_fit", rounds)
    predictions = model.predict_proba(Pool(held, cat_features=cats))[:, 1]
    return predictions, dict(rounds=rounds, parameters=parameters, inner_auc=curves,
                             categorical_features=cats)


def fit_lightgbm(args, fit_x, fit_y, evaluation):
    from compare_pipelines import add_encodings, categorical_frame, cross_fitted_rates, encode_keys, tree
    from spline_offset import spline_offsets
    from train_reference import tree_probabilities

    combined = pd.concat([fit_x, evaluation], ignore_index=True)
    encoded = encode_keys(combined)
    # Category assignments and exact token keys use feature values only.
    categorized = categorical_frame(combined)
    train = categorized.iloc[:len(fit_x)]
    held = categorized.iloc[len(fit_x):]
    labels = np.r_[fit_y, np.zeros(len(held), dtype=fit_y.dtype)]
    train_rates, eval_rates = cross_fitted_rates(
        *encoded, labels, np.arange(len(train)), np.arange(len(train), len(combined)),
    )
    train_margin, eval_margin, _ = spline_offsets(train, fit_y, held, None)
    names = [f"te_{column}" for column in combined]
    estimator = tree(4, 3600, args.threads)
    estimator.fit(add_encodings(train, train_rates, names), fit_y, init_score=train_margin)
    return tree_probabilities(estimator, add_encodings(held, eval_rates, names), eval_margin), dict(
        parameters=estimator.get_params(), inner_folds=4,
    )


def fit_realmlp(args, fit_x, fit_y, evaluation):
    import torch
    from pytabkit import RealMLP_TD_Classifier
    from realmlp_member import model_config, token_features

    torch.set_num_threads(args.threads)
    config = model_config("cpu", args.threads, 4)
    model = RealMLP_TD_Classifier(**config)
    model.fit(token_features(fit_x), fit_y, val_idxs=np.empty(0, dtype=np.int64))
    return model.predict_proba(token_features(evaluation))[:, 1], config


def tabm_inputs(train, evaluation):
    numerical = train.select_dtypes(include="number").columns
    categorical = train.columns.difference(numerical, sort=False)
    values = train[numerical].to_numpy(dtype=np.float32)
    center = np.median(values, axis=0)
    q10, q90 = np.quantile(values, [0.10, 0.90], axis=0)
    scale = np.where(q90 > q10, q90 - q10, 1).astype(np.float32)
    vocabularies = [pd.Index(train[name].drop_duplicates()) for name in categorical]

    def encode(frame):
        num = (frame[numerical].to_numpy(dtype=np.float32) - center) / scale
        cat = np.column_stack([vocab.get_indexer(frame[name]) + 1
                               for name, vocab in zip(categorical, vocabularies, strict=True)])
        return num.clip(-10, 10), cat

    return encode(train), encode(evaluation), [len(vocab) + 1 for vocab in vocabularies]


def fit_tabm(args, fit_x, fit_y, evaluation, fingerprint):
    import torch
    from pytabkit.models.nn_models.tabr_lib import PLREmbeddings
    from pytabkit.models.nn_models.tabm import Model
    from torch import nn
    from torch.nn import functional as F

    class EmbeddedTabM(nn.Module):
        def __init__(self, n_num, cardinalities):
            super().__init__()
            self.numeric = PLREmbeddings(n_num, n_frequencies=16, frequency_scale=0.1, d_embedding=8, lite=False)
            self.categorical = nn.ModuleList([nn.Embedding(size, 8, padding_idx=0) for size in cardinalities])
            self.tabm = Model(
                n_num_features=8 * (n_num + len(cardinalities)), cat_cardinalities=[], n_classes=1,
                backbone=dict(type="MLP", n_blocks=3, d_block=256, dropout=0.1),
                bins=None, arch_type="tabm", k=16,
            )

        def forward(self, x_num, x_cat):
            embeddings = [layer(x_cat[:, i]) for i, layer in enumerate(self.categorical)]
            values = torch.cat([self.numeric(x_num).flatten(1), *embeddings], dim=1)
            return self.tabm(values).squeeze(-1)

    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    accelerator = getattr(torch, device.type) if device.type != "cpu" else None
    train, evaluate, cardinalities = tabm_inputs(fit_x, evaluation)
    fit_num, fit_cat = (torch.as_tensor(value, device=device) for value in train)
    eval_num, eval_cat = (torch.as_tensor(value, device=device) for value in evaluate)
    labels = torch.as_tensor(fit_y, device=device, dtype=torch.float32)
    predictions = np.zeros(len(evaluation))
    timings = []
    for seed in (TABM_SEEDS[:1] if args.stop_after_epoch else TABM_SEEDS):
        torch.manual_seed(seed)
        model = EmbeddedTabM(fit_num.shape[1], cardinalities).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0003)
        checkpoint = args.output_dir / f"tabm_seed{seed}_checkpoint.pt"
        epoch_seconds = []
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != fingerprint:
                raise ValueError(f"{checkpoint}: data or training configuration changed")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            if accelerator:
                accelerator.set_rng_state(saved["accelerator_rng"])
            epoch_seconds = saved["epoch_seconds"]
        model.train()
        for epoch in range(len(epoch_seconds), args.stop_after_epoch or TABM_EPOCHS):
            started = perf_counter()
            for batch in torch.randperm(len(fit_y), device=device).split(1024):
                optimizer.zero_grad(set_to_none=True)
                logits = model(fit_num[batch], fit_cat[batch])
                loss = F.binary_cross_entropy_with_logits(logits, labels[batch, None].expand_as(logits))
                loss.backward()
                optimizer.step()
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Non-finite TabM training loss")
            epoch_seconds.append(perf_counter() - started)
            data = dict(fingerprint=fingerprint, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(), epoch_seconds=epoch_seconds,
                        accelerator_rng=accelerator.get_rng_state() if accelerator else None)
            atomic_write(checkpoint, lambda stream: torch.save(data, stream))
            print(f"TabM seed {seed}, epoch {epoch + 1}/{TABM_EPOCHS}: {epoch_seconds[-1]:.1f}s", flush=True)
        timings.append(epoch_seconds)
        if args.stop_after_epoch:
            return None, dict(epochs=TABM_EPOCHS, model_seed=seed, epoch_seconds=epoch_seconds,
                              estimated_train_seconds=epoch_seconds[0] * TABM_EPOCHS * len(TABM_SEEDS))
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(evaluate[0]), 2048):
                cut = slice(start, start + 2048)
                scores = model(eval_num[cut], eval_cat[cut]).sigmoid().mean(dim=1).cpu().numpy()
                predictions[cut] += scores / len(TABM_SEEDS)
    return predictions, dict(epochs=TABM_EPOCHS, seeds=TABM_SEEDS, epoch_seconds=timings,
                             numeric_embedding="PLR", categorical_embedding_dim=8)


def fit_member(args, inputs):
    full = args.kind == "full"
    fit, cal, hold = (np.arange(len(inputs.ids)), np.empty(0, dtype=int), np.empty(0, dtype=int)) if full else inputs.split(
        args.seed, args.fold, calibration=args.kind == "calibration",
    )
    eval_rows = np.r_[cal, hold]
    evaluation = inputs.train.iloc[eval_rows]
    if args.kind != "calibration":
        order = positions(inputs.test_ids, inputs.sample_ids, "test")
        evaluation = pd.concat([evaluation, inputs.test.iloc[order]], ignore_index=True)
    fit_x, fit_y = inputs.train.iloc[fit], inputs.y[fit]
    packages = {
        "realmlp": ("torch", "pytabkit"), "tabm": ("torch", "pytabkit"),
        "lightgbm": ("lightgbm",), "catboost": ("catboost",), "catboost_large": ("catboost",),
    }
    version = package_versions("numpy", "pandas", "scikit-learn", *packages[args.model])
    metadata = dict(
        model=args.model, fold_seed=args.seed, fold=args.fold, kind=args.kind, input_sha256=inputs.hashes,
        base_fit_id_sha256=id_hash(inputs.ids[fit]), calibration_id_sha256=id_hash(inputs.ids[cal]),
        labeled_fit_y_sha256=id_hash(fit_y), versions=version, device=args.device, threads=args.threads,
        code_sha256={name: file_hash(Path(__file__).with_name(name)) for name in (
            "tabular_members.py", "experiment.py", "train_reference.py", "compare_pipelines.py",
            "spline_offset.py", "realmlp_member.py",
        )},
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output_dir / "metrics.json"
        if path.is_file():
            existing = json.loads(path.read_text())
            if any(existing.get(key) != value for key, value in metadata.items()):
                raise ValueError("Existing fold used a different configuration")
            if all(file_hash(args.output_dir / name) == value for name, value in existing["files_sha256"].items()):
                return existing
        started = perf_counter()
        if args.model == "tabm":
            scores, settings = fit_tabm(args, fit_x, fit_y, evaluation, metadata)
            if scores is None:
                report = dict(metadata, settings=settings, fit_rows=len(fit), seconds=perf_counter() - started)
                write_json(args.output_dir / "progress.json", report)
                return report
        elif args.model in ("catboost", "catboost_large"):
            scores, settings = fit_catboost(args, fit_x, fit_y, evaluation, metadata)
        else:
            runner = fit_lightgbm if args.model == "lightgbm" else fit_realmlp
            scores, settings = runner(args, fit_x, fit_y, evaluation)
        scores = checked(scores, len(evaluation), args.model)
        files = []
        if not full:
            isolated = args.kind == "calibration"
            name = "predictions.npz" if isolated else "oof.npz"
            fields = dict(base_fit_id=inputs.ids[fit]) if isolated else dict(y=inputs.y[hold], fold=inputs.folds[hold])
            prediction = args.output_dir / name
            write_npz(prediction, id=inputs.ids[eval_rows], attrition=scores[:len(eval_rows)], **fields)
            metadata.update(oof_auc=float(roc_auc_score(inputs.y[hold], scores[len(cal):len(eval_rows)])),
                            output_sha256=file_hash(prediction))
            files.append(name)
        if args.kind != "calibration":
            write_npz(args.output_dir / "test.npz", id=inputs.sample_ids, attrition=scores[len(eval_rows):])
            files.append("test.npz")
        metadata.update(seconds=perf_counter() - started, fit_rows=len(fit), settings=settings,
                        files_sha256={name: file_hash(args.output_dir / name) for name in files})
        write_json(path, metadata)
        (args.output_dir / "progress.json").unlink(missing_ok=True)
        return metadata


def assemble(args, inputs):
    oof = np.full(len(inputs.ids), np.nan)
    test = np.empty((len(FOLDS), len(inputs.sample_ids)))
    reports = []
    for fold in FOLDS:
        directory = args.fold_runs / f"fold{fold}"
        metrics = json.loads((directory / "metrics.json").read_text())
        fit, _, hold = inputs.split(args.seed, fold)
        if (
            (metrics["model"], metrics["fold_seed"], metrics["fold"], metrics["kind"], metrics["input_sha256"])
            != (args.model, args.seed, fold, "fold", inputs.hashes)
            or metrics["base_fit_id_sha256"] != id_hash(inputs.ids[fit])
            or any(file_hash(directory / name) != sha for name, sha in metrics["files_sha256"].items())
        ):
            raise ValueError(f"{directory}: unexpected fold provenance")
        oof[hold] = read_predictions(directory / "oof.npz", inputs.ids[hold],
                                     y=inputs.y[hold], folds=inputs.folds[hold])
        test[fold] = read_predictions(directory / "test.npz", inputs.sample_ids)
        reports.append(metrics)
    reference = read_predictions(reference_paths(args.seed)[0], inputs.ids, y=inputs.y, folds=inputs.folds)
    gen_path = args.gentf or RUNS / f"gentf_bag_seed{args.seed}/gentf/oof.npz"
    gen = read_predictions(gen_path, inputs.ids, y=inputs.y, folds=inputs.folds)
    report = dict(
        model=args.model, fold_seed=args.seed, folds=reports, gentf_oof_sha256=file_hash(gen_path),
        oof_auc=float(roc_auc_score(inputs.y, oof)), spearman_vs_gentf=float(spearmanr(oof, gen).statistic),
        single_model_metrics=paired_metrics(inputs.y, inputs.folds, oof, reference),
    )
    write_run(args.output_dir, inputs, oof, test.mean(0), report, test_extra=dict(by_fold=test.T))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lightgbm", "catboost", "catboost_large", "realmlp", "tabm"), required=True)
    parser.add_argument("--kind", choices=("fold", "calibration", "full", "assemble"), default="fold")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--fold-runs", type=Path)
    parser.add_argument("--gentf", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stop-after-epoch", type=int, choices=range(1, TABM_EPOCHS), help="TabM timing probe")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.kind in ("fold", "calibration")) != (args.fold is not None):
        parser.error("Supply --fold for fold and calibration jobs only")
    if args.kind == "assemble" and args.fold_runs is None:
        parser.error("Assembly requires --fold-runs")
    if args.stop_after_epoch and args.model != "tabm":
        parser.error("Use --stop-after-epoch for TabM timing only")
    if args.device != "cpu" and args.model != "tabm":
        parser.error("Use CPU for CatBoost, LightGBM and RealMLP jobs")
    args.folds = args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv"
    inputs = load_inputs(args.data_dir, args.folds, features=args.kind != "assemble")
    result = assemble(args, inputs) if args.kind == "assemble" else fit_member(args, inputs)
    print(json.dumps({key: result[key] for key in ("oof_auc", "spearman_vs_gentf") if key in result}, indent=2))


if __name__ == "__main__":
    main()
