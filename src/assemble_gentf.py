"""Assemble matched GenTF folds and audit a fixed RealMLP blend."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from blend_members import RUNS, normal_scores, test_probabilities
from compare_pipelines import ROOT
from evaluate_gentf_fold import digest
from train_reference import FOLD_COUNT, file_hash, probabilities, unique_ids


FOLD_SEED = 42
MODEL_SEED = 21
BAG_MODEL_SEED = 22
GEN_WEIGHT = 0.25
ALTERNATIVE_WEIGHT = 0.60
SETTINGS = {
    "epochs": 20, "selected_epoch": 20, "width": 256, "layers": 6, "heads": 8,
    "training_batch": 1024, "scoring_batch": 2048, "learning_rate": 0.002,
    "validation_orders": 32, "test_orders": 16,
}
SOURCE = {
    "url": "https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts",
    "file": "gentf_member.py",
    "sha256": "dda12b8c8e2ec60b6c5d90b18c1b3dc26f075108b5c9511199ade620651d5705",
    "license": "CC0-1.0", "published_output_member": "gtf_big_s21",
}
VOCABULARY = {"fields": 27, "slots": 39, "size": 1527, "scope": "unlabeled competition features"}


def member_source(model_seed):
    return dict(SOURCE, published_output_member=f"gtf_big_s{model_seed}")


def read_reference(data_dir, folds_path):
    train = pd.read_csv(data_dir / "train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(data_dir / "test.csv", usecols=["id"])
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    saved_folds = pd.read_csv(folds_path)
    train_ids = unique_ids(train, "train.csv")
    test_ids = unique_ids(test, "test.csv")
    sample_ids = unique_ids(sample, "sample_submission.csv")
    fold_ids = unique_ids(saved_folds, str(folds_path))
    if train_ids.isin(test_ids).any():
        raise ValueError("Train and test IDs must be disjoint.")
    if list(sample) != ["id", "attrition"] or len(sample_ids) != len(test_ids) or not sample_ids.isin(test_ids).all():
        raise ValueError("The sample submission must contain id, attrition and every test ID.")
    if len(fold_ids) != len(train_ids) or not train_ids.isin(fold_ids).all():
        raise ValueError("The saved folds must cover every train ID exactly once.")
    if set(train["attrition"]) != {"Yes", "No"}:
        raise ValueError("Expected Yes and No attrition labels.")
    labels = train["attrition"].eq("Yes").to_numpy(dtype=np.int8)
    folds = saved_folds.set_index("id").loc[train_ids, "fold"].to_numpy()
    if set(folds) != set(range(FOLD_COUNT)):
        raise ValueError("The fold CSV must contain all five fold numbers.")
    return train_ids, labels, folds.astype(np.int8), test_ids, sample_ids


def read_incumbent(directory, train_ids, labels, folds, sample_ids, fold_sha256, fold_seed):
    path = directory / "oof.npz"
    with np.load(path, allow_pickle=False) as data:
        ids = pd.Index(data["id"])
        if not ids.is_unique or len(ids) != len(train_ids):
            raise ValueError(f"{path} has invalid OOF ID coverage.")
        positions = ids.get_indexer(train_ids)
        if (positions < 0).any():
            raise ValueError(f"{path} is missing train IDs.")
        np.testing.assert_array_equal(data["y"][positions], labels)
        np.testing.assert_array_equal(data["fold"][positions], folds)
        oof = probabilities(data["attrition"][positions], len(train_ids), str(path))
    test = test_probabilities(directory / "submission.csv", sample_ids) if fold_seed == FOLD_SEED else None
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    if (metrics["fold_seed"], metrics["fold_sha256"]) != (fold_seed, fold_sha256):
        raise ValueError("The incumbent metrics describe a different saved fold split.")
    if (metrics["train_rows"], metrics["test_rows"]) != (len(train_ids), len(sample_ids)):
        raise ValueError("The incumbent metrics have unexpected train or test counts.")
    auc = float(roc_auc_score(labels, oof))
    if not np.isclose(auc, metrics["oof_auc"], rtol=0, atol=1e-12):
        raise ValueError("The incumbent OOF probabilities disagree with its saved AUC.")
    return oof, test, auc


def read_fold(directory, train_ids, labels, folds, test_ids, fold_seed, model_seed, settings):
    paths = {"metrics": directory / "gentf_full_metrics.json", "val": directory / "gentf_full_val.csv"}
    if settings["test_orders"]:
        paths["test"] = directory / "gentf_full_test.csv"
    metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    fold = metrics["fold"]
    if type(fold) is not int or fold not in range(FOLD_COUNT) or metrics["fold_seed"] != fold_seed:
        raise ValueError(f"{directory} does not describe a known seed-{fold_seed} fold.")
    if metrics["model_seed"] != model_seed or metrics["settings"] != settings:
        raise ValueError(f"{directory} does not match the fixed model and scoring settings.")
    if metrics["source"] != member_source(model_seed) or metrics["vocabulary"] != VOCABULARY:
        raise ValueError(f"{directory} does not match the GenTF source or vocabulary.")
    losses = np.asarray(metrics["train_loss_by_epoch"], dtype=np.float64)
    phases = ["train_seconds", "val_seconds"]
    if "test" in paths:
        phases.append("test_seconds")
    durations = np.array([metrics.get(key, np.nan) for key in phases], dtype=np.float64)
    if losses.shape != (settings["epochs"],) or not np.isfinite(losses).all():
        raise ValueError(f"{directory} does not record all fixed training epochs.")
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError(f"{directory} does not record every expected completed phase.")

    held = folds == fold
    expected_counts = (int((~held).sum()), int(held.sum()), len(test_ids))
    if (metrics["fit_rows"], metrics["val_rows"], metrics["test_rows"]) != expected_counts:
        raise ValueError(f"{directory} has incorrect training, validation or test row counts.")
    hashes = {
        "train_id": digest(train_ids), "folds": digest(folds),
        f"fold{fold}_fit_id": digest(train_ids[~held]), f"fold{fold}_val_id": digest(train_ids[held]),
        "test_id": digest(test_ids),
    }
    if metrics["hashes"] != hashes:
        raise ValueError(f"{directory} has mismatched train, fold or test ID hashes.")

    validation = pd.read_csv(paths["val"], float_precision="round_trip")
    np.testing.assert_array_equal(validation["id"], train_ids[held], err_msg=str(paths["val"]))
    np.testing.assert_array_equal(validation["target"], labels[held], err_msg=str(paths["val"]))
    np.testing.assert_array_equal(validation["fold"], folds[held], err_msg=str(paths["val"]))
    validation_scores = validation["log_odds"].to_numpy(dtype=np.float64)
    if not np.isfinite(validation_scores).all():
        raise ValueError(f"{directory} has non-finite validation log odds.")
    test_scores = None
    if "test" in paths:
        test = pd.read_csv(paths["test"], float_precision="round_trip")
        np.testing.assert_array_equal(test["id"], test_ids, err_msg=str(paths["test"]))
        test_scores = test["log_odds"].to_numpy(dtype=np.float64)
        if not test["fold"].eq(fold).all() or not np.isfinite(test_scores).all():
            raise ValueError(f"{directory} has mismatched test folds or non-finite test log odds.")
    auc = float(roc_auc_score(labels[held], validation_scores))
    curve = metrics["auc_by_orders"]
    if set(curve) != {"1", "2", "4", "8", "16", "32"} or not all(0 <= value <= 1 for value in curve.values()):
        raise ValueError(f"{directory} does not record the full finite validation order curve.")
    if not np.allclose([metrics["auc"], curve["32"]], auc, rtol=0, atol=1e-12):
        raise ValueError(f"{directory} has an AUC mismatch between metrics and validation scores.")
    return fold, validation_scores, test_scores, {
        "fold": fold, "rows": expected_counts[1], "auc": auc, "directory": str(directory),
        "gpu": metrics["gpu"], "versions": metrics["versions"], "id_hashes": hashes,
        "sha256": {name: file_hash(path) for name, path in paths.items()},
    }


def write_predictions(output, train_ids, labels, folds, oof, sample_ids, test, **oof_extra):
    output.mkdir()
    np.savez_compressed(output / "oof.npz", id=train_ids.to_numpy(), y=labels, fold=folds, attrition=oof, **oof_extra)
    if test is not None:
        pd.DataFrame({"id": sample_ids, "attrition": test}).to_csv(output / "submission.csv", index=False)
        np.testing.assert_array_equal(test_probabilities(output / "submission.csv", sample_ids), test)


def collect_model(fold_dirs, rows, fold_seed, model_seed, settings):
    train_ids, labels, folds, test_ids, _ = rows
    oof_log_odds = np.full(len(train_ids), np.nan)
    test_log_odds_by_fold = None
    if settings["test_orders"]:
        test_log_odds_by_fold = np.full((FOLD_COUNT, len(test_ids)), np.nan)
    fold_reports = {}
    for directory in fold_dirs:
        fold, validation, test, record = read_fold(
            directory, train_ids, labels, folds, test_ids, fold_seed, model_seed, settings,
        )
        if fold in fold_reports:
            raise ValueError(f"Fold {fold} was supplied more than once for model seed {model_seed}.")
        oof_log_odds[folds == fold] = validation
        if test_log_odds_by_fold is not None:
            test_log_odds_by_fold[fold] = test
        fold_reports[fold] = record
    if set(fold_reports) != set(range(FOLD_COUNT)):
        raise ValueError(f"Model seed {model_seed} needs one completed export for each of the five folds.")
    return oof_log_odds, test_log_odds_by_fold, fold_reports


def rank_blend(ranks, gentf_weight):
    incumbent, gentf = ranks
    return ndtr((1 - gentf_weight) * incumbent + gentf_weight * gentf)


def rank_diversity(primary, alternative):
    correlation = None
    if np.ptp(primary) > 0 and np.ptp(alternative) > 0:
        correlation = float(spearmanr(primary, alternative).statistic)
    # Select equal-size top deciles and break ties in canonical ID order.
    top_rows = (len(primary) + 9) // 10
    primary_top = np.argsort(-primary, kind="stable")[:top_rows]
    alternative_top = np.argsort(-alternative, kind="stable")[:top_rows]
    overlap = len(np.intersect1d(primary_top, alternative_top, assume_unique=True))
    return {
        "spearman": correlation, "top_decile_rows": top_rows, "top_decile_overlap_rows": overlap,
        "top_decile_overlap_pct": 100 * overlap / top_rows,
        "top_decile_membership_disagreement_pct": 200 * (top_rows - overlap) / len(primary),
    }


def write_alternative(output, rows, oof_ranks, test_ranks, primary_scores, primary_report):
    train_ids, labels, folds, _, sample_ids = rows
    primary_oof, primary_test = primary_scores
    oof = rank_blend(oof_ranks, ALTERNATIVE_WEIGHT)
    test = rank_blend(test_ranks, ALTERNATIVE_WEIGHT) if test_ranks is not None else None
    oof_auc = float(roc_auc_score(labels, oof))
    scores = []
    for row in primary_report["folds"]:
        held = folds == row["fold"]
        auc = float(roc_auc_score(labels[held], oof[held]))
        scores.append({"fold": row["fold"], "rows": row["rows"], "auc": auc, "primary_auc": row["auc"],
                       "delta_vs_primary": auc - row["auc"], "delta_vs_incumbent": auc - row["incumbent_auc"]})
    primary_auc = primary_report["oof_auc"]
    incumbent_auc = primary_report["incumbent_auc"]
    report = {
        "fold_seed": primary_report["fold_seed"], "train_rows": len(train_ids), "test_rows": len(sample_ids),
        "rank_scope": primary_report["rank_scope"], "primary_auc": primary_auc, "incumbent_auc": incumbent_auc,
        "incumbent_weight": 1 - ALTERNATIVE_WEIGHT, "gentf_weight": ALTERNATIVE_WEIGHT,
        "oof_auc": oof_auc, "delta_vs_primary": oof_auc - primary_auc, "delta_vs_incumbent": oof_auc - incumbent_auc,
        "folds_better_than_primary": sum(row["delta_vs_primary"] > 0 for row in scores), "folds": scores,
        "rank_diversity_vs_primary": {"oof": rank_diversity(primary_oof, oof)},
    }
    if test is not None:
        report["rank_diversity_vs_primary"]["test"] = rank_diversity(primary_test, test)
    write_predictions(output, train_ids, labels, folds, oof, sample_ids, test)
    report["output_sha256"] = {path.name: file_hash(path) for path in sorted(output.iterdir())}
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def write_candidate(output, rows, incumbent, reference, models, settings, control=None):
    train_ids, labels, folds, test_ids, sample_ids = rows
    base_oof, base_test, base_auc = incumbent
    oof_log_odds, test_log_odds_by_fold, source_folds = models[MODEL_SEED]
    if len(models) > 1:
        # Each model contributed exactly one score for each ID on the same held fold.
        oof_log_odds = np.mean([model[0] for model in models.values()], axis=0)
        if test_log_odds_by_fold is not None:
            test_log_odds_by_fold = np.mean([model[1] for model in models.values()], axis=0)
    member_oof = probabilities(expit(oof_log_odds), len(train_ids), "GenTF OOF")
    member_auc = float(roc_auc_score(labels, oof_log_odds))
    oof_ranks = (normal_scores(base_oof), normal_scores(oof_log_odds))
    blend_oof = rank_blend(oof_ranks, GEN_WEIGHT)
    test_ranks = blend_test = member_submission = None
    if test_log_odds_by_fold is not None:
        test_log_odds = test_log_odds_by_fold.mean(axis=0)
        order = test_ids.get_indexer(sample_ids)
        member_test = probabilities(expit(test_log_odds), len(test_ids), "GenTF test")
        member_submission = member_test[order]
        test_ranks = (normal_scores(base_test), normal_scores(test_log_odds[order]))
        blend_test = rank_blend(test_ranks, GEN_WEIGHT)

    blend_auc = float(roc_auc_score(labels, blend_oof))
    delta = blend_auc - base_auc
    fold_scores = []
    member_folds = []
    for fold in range(FOLD_COUNT):
        held = folds == fold
        before = float(roc_auc_score(labels[held], base_oof[held]))
        after = float(roc_auc_score(labels[held], blend_oof[held]))
        fold_record = source_folds[fold]
        if len(models) > 1:
            fold_record = {
                "fold": fold, "rows": int(held.sum()), "auc": float(roc_auc_score(labels[held], oof_log_odds[held])),
                "models": {str(seed): model[2][fold] for seed, model in models.items()},
            }
        member_folds.append(fold_record)
        score = {"fold": fold, "rows": int(held.sum()), "incumbent_auc": before,
                 "gentf_auc": fold_record["auc"], "auc": after, "delta": after - before}
        if control is not None:
            control_fold = control["folds"][fold]
            score.update({
                "control_auc": control_fold["auc"], "delta_vs_control": after - control_fold["auc"],
                "gentf_control_auc": control_fold["gentf_auc"],
                "gentf_delta_vs_control": fold_record["auc"] - control_fold["gentf_auc"],
            })
        fold_scores.append(score)

    member_report = {
        **reference, "oof_auc": member_auc, "folds": member_folds,
        "settings": settings, "vocabulary": VOCABULARY,
    }
    if len(models) == 1:
        member_report["model_seed"] = MODEL_SEED
        member_report["source"] = member_source(MODEL_SEED)
    else:
        member_report["model_seeds"] = list(models)
        member_report["sources"] = {str(seed): member_source(seed) for seed in models}
        member_report["oof_aggregation"] = "arithmetic mean of model log odds on each ID's exact held fold"
    rank_scope = "all OOF rows together"
    if test_log_odds_by_fold is not None:
        rank_scope += " and all test rows separately"
        aggregation = "five fold log odds" if len(models) == 1 else "model and fold log odds"
        member_report["test_aggregation"] = f"arithmetic mean of {aggregation} before sigmoid or normal ranking"

    blend_report = {
        **reference, "incumbent_auc": base_auc, "gentf_auc": member_auc, "oof_auc": blend_auc,
        "delta": delta, "folds_better": sum(row["delta"] > 0 for row in fold_scores), "folds": fold_scores,
        "incumbent_weight": 1 - GEN_WEIGHT, "gentf_weight": GEN_WEIGHT,
        "rank_scope": rank_scope,
        "promotion_rule": "strictly positive pooled OOF AUC delta",
        "promotion_eligible": delta > 0,
    }
    if control is not None:
        blend_report.update({
            "control": {"directory": "control", "output_sha256": control["output_sha256"]},
            "control_auc": control["oof_auc"], "delta_vs_control": blend_auc - control["oof_auc"],
            "gentf_control_auc": control["gentf_auc"], "gentf_delta_vs_control": member_auc - control["gentf_auc"],
            "folds_better_than_control": sum(row["delta_vs_control"] > 0 for row in fold_scores),
        })
    write_predictions(output, train_ids, labels, folds, blend_oof, sample_ids, blend_test)
    member = output / "gentf"
    write_predictions(member, train_ids, labels, folds, member_oof, sample_ids, member_submission, log_odds=oof_log_odds)
    if test_log_odds_by_fold is not None:
        np.savez_compressed(member / "test.npz", id=test_ids.to_numpy(), attrition=member_test,
                            log_odds=test_log_odds, log_odds_by_fold=test_log_odds_by_fold)
    member_report["output_sha256"] = {path.name: file_hash(path) for path in sorted(member.iterdir())}
    (member / "metrics.json").write_text(json.dumps(member_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    blend_report["gentf_sha256"] = member_report["output_sha256"]
    blend_report["output_sha256"] = {path.name: file_hash(path) for path in sorted(output.iterdir()) if path.is_file()}
    if control is not None:
        alternative = write_alternative(
            output / "alternative", rows, oof_ranks, test_ranks, (blend_oof, blend_test), blend_report,
        )
        blend_report["alternative"] = {"directory": "alternative", **{
            key: alternative[key] for key in ("gentf_weight", "oof_auc", "delta_vs_primary", "folds_better_than_primary",
                                               "output_sha256")
        }}
    return blend_report


def assemble(fold_dirs, data_dir, folds_path, incumbent_path, output, *, fold_seed=FOLD_SEED, second_fold_dirs=None):
    rows = read_reference(data_dir, folds_path)
    train_ids, labels, folds, _, sample_ids = rows
    inputs = {name: file_hash(data_dir / name) for name in ("train.csv", "test.csv", "sample_submission.csv")}
    inputs["fold_csv"] = file_hash(folds_path)
    incumbent = read_incumbent(incumbent_path, train_ids, labels, folds, sample_ids, inputs["fold_csv"], fold_seed)
    incumbent_files = ["oof.npz", "metrics.json"]
    if incumbent[1] is not None:
        incumbent_files.append("submission.csv")
    reference = {
        "fold_seed": fold_seed, "train_rows": len(train_ids), "test_rows": len(sample_ids), "input_sha256": inputs,
        "incumbent": {"directory": str(incumbent_path), "sha256": {
            name: file_hash(incumbent_path / name) for name in incumbent_files
        }},
    }
    settings = dict(SETTINGS, test_orders=SETTINGS["test_orders"] if fold_seed == FOLD_SEED else 0)
    models = {MODEL_SEED: collect_model(fold_dirs, rows, fold_seed, MODEL_SEED, settings)}
    if second_fold_dirs is not None:
        models[BAG_MODEL_SEED] = collect_model(second_fold_dirs, rows, fold_seed, BAG_MODEL_SEED, settings)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        run = Path(temporary) / "run"
        control = None
        if second_fold_dirs is not None:
            control_output = Path(temporary) / "control"
            control = write_candidate(control_output, rows, incumbent, reference, {MODEL_SEED: models[MODEL_SEED]}, settings)
            (control_output / "metrics.json").write_text(json.dumps(control, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        blend_report = write_candidate(run, rows, incumbent, reference, models, settings, control)
        (run / "metrics.json").write_text(json.dumps(blend_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if control is not None:
            control_output.rename(run / "control")
        if output.exists():
            raise FileExistsError(output)
        run.rename(output)
    return blend_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-seed", type=int, choices=(42, 7), default=FOLD_SEED,
                        help="Use seed 42 for test output or seed 7 for OOF-only verification")
    parser.add_argument("--bag", action="store_true", help="Pair seeds 21 and 22 and retain the control and 60%% alternative")
    parser.add_argument("--fold-dir", type=Path, action="append", help="One model-seed-21 export directory")
    parser.add_argument("--model22-fold-dir", type=Path, action="append", help="One model-seed-22 export directory")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path, help="Override the saved fold CSV for the requested split")
    parser.add_argument("--incumbent", type=Path, help="Override the base blend for the requested split")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.fold_dir is None and not args.bag:
        parser.error("provide five distinct --fold-dir arguments")
    if args.model22_fold_dir is not None and not args.bag:
        parser.error("--model22-fold-dir requires --bag")
    fold_dirs = args.fold_dir or [RUNS / f"gentf_full_fold{fold}_seed{args.fold_seed}" for fold in range(FOLD_COUNT)]
    second_fold_dirs = None
    if args.bag:
        second_fold_dirs = args.model22_fold_dir or [
            RUNS / f"gentf_full_fold{fold}_seed{args.fold_seed}_model22" for fold in range(FOLD_COUNT)
        ]
    for flag, directories in (("--fold-dir", fold_dirs), ("--model22-fold-dir", second_fold_dirs)):
        if directories is not None and (len(directories) != FOLD_COUNT or len({p.resolve() for p in directories}) != FOLD_COUNT):
            parser.error(f"provide five distinct {flag} arguments")
    if args.output_dir.exists():
        parser.error(f"output directory already exists {args.output_dir}")
    folds_path = args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.fold_seed}.csv"
    incumbent_path = args.incumbent or RUNS / f"blend_realmlp_token_seed{args.fold_seed}"
    report = assemble(
        fold_dirs, args.data_dir, folds_path, incumbent_path, args.output_dir,
        fold_seed=args.fold_seed, second_fold_dirs=second_fold_dirs,
    )
    print(f"GenTF OOF AUC {report['gentf_auc']:.9f}")
    print(f"25% GenTF blend OOF AUC {report['oof_auc']:.9f}, delta {report['delta']:+.9f}, "
          f"{report['folds_better']}/{FOLD_COUNT} positive folds, eligible {report['promotion_eligible']}")
    if args.bag:
        print(f"25% GenTF model-21 control OOF AUC {report['control_auc']:.9f}, "
              f"bag delta {report['delta_vs_control']:+.9f}, "
              f"{report['folds_better_than_control']}/{FOLD_COUNT} positive folds")
        alternative = report["alternative"]
        print(f"60% GenTF bag OOF AUC {alternative['oof_auc']:.9f}, "
              f"delta {alternative['delta_vs_primary']:+.9f} vs 25% bag, "
              f"{alternative['folds_better_than_primary']}/{FOLD_COUNT} positive folds")


if __name__ == "__main__":
    main()
