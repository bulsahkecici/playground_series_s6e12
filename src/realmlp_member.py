"""Train a fixed four-epoch RealMLP on label-free decimal and income tokens."""

import argparse
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
# Load PyTorch before the shared LightGBM helpers on macOS.
import torch
from sklearn.metrics import roc_auc_score

from compare_pipelines import ROOT, categorical_frame
from train_reference import FOLD_COUNT, file_hash, load_inputs, probabilities


DECIMAL_FIELDS = (
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
    "overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
    "work_life_balance_score", "last_review_score", "perceived_ai_job_risk",
)
EPOCHS = 4
SOURCE = "https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83899"


def token_features(frame):
    tokens = {}
    for column in DECIMAL_FIELDS:
        tenths = np.rint(frame[column].to_numpy() * 10).astype(np.int32)
        tokens[f"{column}_integer"] = tenths // 10
        tokens[f"{column}_decimal"] = tenths % 10
    income = frame["monthly_income"].to_numpy(dtype=np.int32)
    five_digits = income >= 10_000
    tokens["income_leading_digits"] = np.where(five_digits, income // 100, income // 10)
    tokens["income_tail"] = np.where(five_digits, 100 + income % 100, income % 10)
    raw = categorical_frame(frame.astype({"uses_ai_tools_at_work": np.int8}))
    return pd.concat([raw, pd.DataFrame(tokens, index=frame.index)], axis=1)


def model_config(device, threads, ensemble):
    return dict(
        device=device, n_threads=threads, n_ens=ensemble, random_state=0,
        n_epochs=EPOCHS, stop_epoch=EPOCHS, use_early_stopping=False, verbosity=1,
        batch_size=512, predict_batch_size=1024, lr=0.04, wd=0.0236, sq_mom=0.988,
        lr_sched="lin_cos_log_15", wd_sched="cos_log_15", first_layer_lr_factor=0.25,
        embedding_size=5, max_one_hot_cat_size=18, hidden_sizes=[512, 256, 128], act="silu",
        p_drop=0.05, p_drop_sched="expm4t", plr_hidden_1=16, plr_hidden_2=8,
        plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=2.33,
        ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False, bias_init_mode="neg-uniform-dynamic-2",
        tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
    )


def run(args):
    from pytabkit import RealMLP_TD_Classifier

    torch.set_num_threads(args.threads)
    start = perf_counter()
    data_dir, fold_path, output = args.data_dir, args.folds, args.output_dir
    x, xt, y, train_ids, test_ids, sample_ids, folds = load_inputs(data_dir, fold_path)
    x, xt = token_features(x), token_features(xt)
    params = model_config(args.device, args.threads, args.ensemble)
    output.mkdir(parents=True)
    oof = np.full(len(y), np.nan)
    test_by_fold = np.empty((FOLD_COUNT, len(xt)))
    scores = []
    for fold in range(FOLD_COUNT):
        fold_start = perf_counter()
        fit = folds != fold
        hold = ~fit
        model = RealMLP_TD_Classifier(**params)
        model.fit(x.loc[fit], y[fit], val_idxs=np.empty(0, dtype=np.int64))
        oof[hold] = probabilities(model.predict_proba(x.loc[hold])[:, 1], hold.sum(), f"Fold {fold} OOF")
        test_by_fold[fold] = probabilities(model.predict_proba(xt)[:, 1], len(xt), f"Fold {fold} test")
        auc = float(roc_auc_score(y[hold], oof[hold]))
        seconds = perf_counter() - fold_start
        scores.append({"fold": fold, "rows": int(hold.sum()), "auc": auc, "seconds": seconds})
        print(f"fold {fold + 1}/{FOLD_COUNT}: AUC {auc:.9f}, {seconds:.1f}s", flush=True)
        del model

    probabilities(oof, len(y), "Complete OOF")
    test = probabilities(test_by_fold.mean(axis=0), len(xt), "Mean test")
    submission = pd.DataFrame({"attrition": test}, index=test_ids).loc[sample_ids]
    submission.to_csv(output / "submission.csv")
    np.savez_compressed(output / "oof.npz", id=train_ids.to_numpy(), y=y, fold=folds, attrition=oof)
    np.savez_compressed(output / "test.npz", id=test_ids.to_numpy(), attrition=test, by_fold=test_by_fold)
    files = {name: data_dir / f"{name}.csv" for name in ("train", "test", "sample_submission")}
    files["folds"] = fold_path
    report = {
        "oof_auc": float(roc_auc_score(y, oof)), "folds": scores,
        "train_rows": len(x), "test_rows": len(xt), "features": x.columns.to_list(),
        "model_parameters": params, "validation_rows_passed_to_fit": 0,
        "source": SOURCE, "external_training_labels": False,
        "versions": {p: importlib.metadata.version(p) for p in ("pytabkit", "torch", "numpy", "pandas", "scikit-learn")},
        "input_sha256": {name: file_hash(path) for name, path in files.items()},
        "seconds": perf_counter() - start,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"OOF AUC {report['oof_auc']:.9f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path, default=ROOT / "artifacts/folds/stratified5_seed42.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ensemble", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.ensemble < 1:
        parser.error("--threads and --ensemble must be positive")
    run(args)


if __name__ == "__main__":
    main()
