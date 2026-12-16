"""Evaluate matched GenTF pilots and assemble validated fold/seed predictions."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from baseline import components, default_members, fixed_mix
from experiment import (
    FOLDS, ROOT, RUNS, SEEDS, TARGET_AUC, checked, file_hash, id_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, reference_paths, write_json, write_npz, write_run,
)

MIN_EXTRA_SEED_DELTA = 0.00002


def checkpoint_run(directory, inputs, seed, fold, kind="fold"):
    metrics = json.loads((directory / "metrics.json").read_text())
    if (metrics["fold_seed"], metrics["fold"], metrics["kind"], metrics["input_sha256"]) != (
        seed, fold, kind, inputs.hashes,
    ):
        raise ValueError(f"{directory}: incorrect GenTF run identity")
    if metrics["epochs_completed"] != metrics["settings"]["epochs"]:
        raise ValueError(f"{directory}: incomplete GenTF schedule")
    expected = {"test.npz"} if kind == "full" else {"oof.npz", "test.npz"}
    if set(metrics["files_sha256"]) != expected or any(
        file_hash(directory / name) != digest for name, digest in metrics["files_sha256"].items()
    ):
        raise ValueError(f"{directory}: incorrect completed output hashes")
    if kind != "full":
        fit, _, hold = inputs.split(seed, fold)
        if metrics["base_fit_id_sha256"] != id_hash(inputs.ids[fit]):
            raise ValueError(f"{directory}: base fit IDs disagree with saved split")
        values = read_predictions(directory / "oof.npz", inputs.ids[hold],
                                  y=inputs.y[hold], folds=inputs.folds[hold], key="log_odds")
        if not np.isclose(roc_auc_score(inputs.y[hold], values), metrics["oof_auc"], rtol=0, atol=1e-12):
            raise ValueError(f"{directory}: saved AUC does not match fold predictions")
    return metrics


def archived_logits(inputs, seed, fold, model_seed):
    tag = "" if model_seed == 21 else f"_model{model_seed}"
    path = RUNS / f"gentf_full_fold{fold}_seed{seed}{tag}/gentf_full_val.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    hold = inputs.folds == fold
    order = positions(frame.id, inputs.ids[hold], path)
    np.testing.assert_array_equal(frame.target.to_numpy()[order], inputs.y[hold])
    np.testing.assert_array_equal(frame.fold.to_numpy()[order], inputs.folds[hold])
    return checked(frame.log_odds.to_numpy()[order], hold.sum(), path, probability=False)


def pilot(args, inputs):
    control = checkpoint_run(args.control, inputs, args.seed, args.fold)
    masked = checkpoint_run(args.masked, inputs, args.seed, args.fold)
    match = ("settings", "model_seed", "device", "accelerator", "versions", "code_sha256", "base_fit_id_sha256")
    if control["semi"] or not masked["semi"] or any(control[key] != masked[key] for key in match):
        raise ValueError("Pilot requires matched control and masked fits on the same accelerator")
    if control["model_seed"] != 21 or not masked["masked_rows"] or control["masked_rows"]:
        raise ValueError("Pilot replaces model seed 21 and retains archived model seed 22")
    _, _, hold = inputs.split(args.seed, args.fold)
    y, folds = inputs.y[hold], inputs.folds[hold]
    base = tuple(part[hold] for part in components(inputs, args.seed))
    partner = archived_logits(inputs, args.seed, args.fold, 22)
    legacy = archived_logits(inputs, args.seed, args.fold, 21)
    before = read_predictions(args.control / "oof.npz", inputs.ids[hold], y=y, folds=folds, key="log_odds")
    after = read_predictions(args.masked / "oof.npz", inputs.ids[hold], y=y, folds=folds, key="log_odds")

    def auc(values):
        return float(roc_auc_score(y, values))

    def blend(values):
        return auc(fixed_mix((values + partner) / 2, base, folds))

    control_auc, masked_auc, archived_auc = map(auc, (before, after, legacy))
    control_blend, masked_blend, archived_blend = map(blend, (before, after, legacy))
    report = dict(
        fold_seed=args.seed, fold=args.fold, rows=len(y), control_auc=control_auc, masked_auc=masked_auc,
        archived_auc=archived_auc, control_blend_auc=control_blend, masked_blend_auc=masked_blend,
        archived_blend_auc=archived_blend, single_delta=masked_auc - control_auc,
        blend_delta=masked_blend - control_blend, single_delta_archived=masked_auc - archived_auc,
        blend_delta_archived=masked_blend - archived_blend,
        passes=min(masked_auc - control_auc, masked_blend - control_blend) > 0,
        control_sha256=control["files_sha256"], masked_sha256=masked["files_sha256"],
    )
    write_json(args.report, report)
    return report


def load_fields(path, ids):
    with np.load(path, allow_pickle=False) as archive:
        order = positions(archive["id"], ids, path)
        llr = checked(archive["field_llr"][order], len(ids), path, probability=False)
        log_odds = checked(archive["log_odds"][order], len(ids), path, probability=False)
    return log_odds, llr


COLAB_OUTPUT_FILES = {"metrics.json", "oof.npz", "test.npz"}


def colab_fold_archives(args):
    member = f"seed{args.seed}_{args.variant}_model{args.model_seed}"
    allowed = {f"{member}_fold{fold}.zip" for fold in FOLDS}
    for path in args.archives:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if sorted(names) == sorted(COLAB_OUTPUT_FILES):
                yield str(path), archive
                continue
            if not names or len(set(names)) != len(names) or set(names) - allowed:
                raise ValueError(f"{path}: unexpected files in the Colab export bundle")
            for name in sorted(names):
                with archive.open(name) as source, TemporaryFile() as temporary:
                    shutil.copyfileobj(source, temporary)
                    temporary.seek(0)
                    with ZipFile(temporary) as fold_archive:
                        yield f"{path}/{name}", fold_archive


def import_colab(args, inputs):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for path, archive in colab_fold_archives(args):
        with TemporaryDirectory(dir=args.output_dir) as staging:
            if sorted(archive.namelist()) != sorted(COLAB_OUTPUT_FILES):
                raise ValueError(f"{path}: expected exactly the three completed output files")
            folder = Path(staging) / "checked"
            folder.mkdir()
            for name in COLAB_OUTPUT_FILES:
                with archive.open(name) as source, (folder / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
            report = json.loads((folder / "metrics.json").read_text())
            fold = report["fold"]
            if (
                type(fold) is not int or fold not in FOLDS or report["model_seed"] != args.model_seed
                or report["semi"] is not (args.variant == "masked")
            ):
                raise ValueError(f"{path}: unexpected fold, model seed or training variant")
            checkpoint_run(folder, inputs, args.seed, fold)
            _, _, hold = inputs.split(args.seed, fold)
            for name, ids in (("oof.npz", inputs.ids[hold]), ("test.npz", inputs.sample_ids)):
                prediction = folder / name
                values, fields = load_fields(prediction, ids)
                read_predictions(prediction, ids)
                if fields.shape != (len(ids), len(report["field_slots"])):
                    raise ValueError(f"{path}: {name} has an incorrect field LLR shape")
                np.testing.assert_allclose(
                    fields.sum(axis=1, dtype=np.float64) + report["log_prior"], values, atol=5e-5, rtol=0,
                )
                if name == "test.npz":
                    with np.load(prediction, allow_pickle=False) as data:
                        np.testing.assert_array_equal(data["id"], ids)
            destination = args.output_dir / f"fold{fold}"
            if destination.exists() or destination.is_symlink():
                if any(not (destination / name).is_file()
                       or file_hash(destination / name) != file_hash(folder / name) for name in COLAB_OUTPUT_FILES):
                    raise FileExistsError(f"{destination}: a different completed fold is already present")
            else:
                folder.rename(destination)
            reports.append(dict(fold=fold, oof_auc=report["oof_auc"], directory=str(destination)))
    return reports


def assemble(args, inputs):
    base = components(inputs, args.seed)
    report = {"fold_seed": args.seed, "members": []}
    oof = np.zeros(len(inputs.ids))
    test = np.zeros(len(inputs.sample_ids))
    fields, test_fields, slot_names = None, None, None
    model_seeds = set()
    variant = None
    for member in args.member:
        fold_reports = [checkpoint_run(member / f"fold{fold}", inputs, args.seed, fold) for fold in FOLDS]
        first = fold_reports[0]
        if variant is None:
            variant = first["semi"], first["settings"]
        if first["model_seed"] in model_seeds or any(
            (entry["semi"], entry["settings"], entry["model_seed"]) != (*variant, first["model_seed"])
            for entry in fold_reports
        ):
            raise ValueError("Bag requires distinct seeds with common model settings and variant")
        model_seeds.add(first["model_seed"])
        for fold, entry in enumerate(fold_reports):
            if fields is None:
                slot_names = entry["field_slots"]
                fields = np.zeros((len(oof), len(slot_names)), dtype=np.float32)
                test_fields = np.zeros((len(test), len(slot_names)), dtype=np.float32)
            if slot_names != entry["field_slots"]:
                raise ValueError("Field slot order differs across folds or models")
            hold = inputs.folds == fold
            folder = member / f"fold{fold}"
            logits, llr = load_fields(folder / "oof.npz", inputs.ids[hold])
            test_logits, test_llr = load_fields(folder / "test.npz", inputs.sample_ids)
            np.testing.assert_allclose(llr.sum(1, dtype=np.float64) + entry["log_prior"], logits, atol=5e-5, rtol=0)
            np.testing.assert_allclose(test_llr.sum(1, dtype=np.float64) + entry["log_prior"], test_logits, atol=5e-5, rtol=0)
            oof[hold] += logits / len(args.member)
            fields[hold] += llr / len(args.member)
            test += test_logits / (len(args.member) * len(FOLDS))
            test_fields += test_llr / (len(args.member) * len(FOLDS))
        report["members"].append(dict(path=str(member), model_seed=first["model_seed"], folds=fold_reports))
    scores = fixed_mix(oof, base, inputs.folds)
    archived = RUNS / f"gentf_bag_seed{args.seed}/gentf/oof.npz"
    comparator = fixed_mix(read_predictions(archived, inputs.ids, y=inputs.y, folds=inputs.folds, key="log_odds"),
                           base, inputs.folds)
    previous = comparator
    if args.previous:
        previous_gentf = read_predictions(args.previous / "oof.npz", inputs.ids,
                                          y=inputs.y, folds=inputs.folds, key="log_odds")
        previous = fixed_mix(previous_gentf, base, inputs.folds)
    reference = read_predictions(reference_paths(args.seed)[0], inputs.ids, y=inputs.y, folds=inputs.folds)
    report.update(
        semi=variant[0], settings=variant[1], field_slots=slot_names, model_seeds=sorted(model_seeds),
        oof_auc=float(roc_auc_score(inputs.y, oof)),
        paired_blend=paired_metrics(inputs.y, inputs.folds, scores, comparator),
        marginal_blend=paired_metrics(inputs.y, inputs.folds, scores, previous),
        paired_archival_reference=paired_metrics(inputs.y, inputs.folds, scores, reference),
        versions=package_versions("numpy", "pandas", "scipy", "scikit-learn"),
    )
    report["passes_seed_floor"] = report["marginal_blend"]["delta"] >= MIN_EXTRA_SEED_DELTA
    write_run(args.output_dir, inputs, expit(oof), expit(test), report,
              oof_extra=dict(field_llr=fields, log_odds=oof),
              test_extra=dict(field_llr=test_fields, log_odds=test))
    return {key: report[key] for key in ("oof_auc", "paired_blend", "marginal_blend", "passes_seed_floor")}


def extra_seed(args, inputs):
    members = default_members(args.seed)
    old_oof = members[0]["oof"]
    old_test = members[0]["test"]
    cached = json.loads((old_oof.parent / "metrics.json").read_text())
    added = json.loads((args.member / "metrics.json").read_text())
    old_seeds = cached["model_seeds"]
    new_seeds = added["model_seeds"]
    if added["semi"] or len(new_seeds) != 1 or set(old_seeds) & set(new_seeds):
        raise ValueError("Expected one new supervised seed outside the archived GenTF bag")
    legacy_inputs = {f"{name}.csv": digest for name, digest in inputs.hashes.items() if name != "folds"}
    legacy_inputs["fold_csv"] = inputs.hashes["folds"]
    if (
        added["input_sha256"] != inputs.hashes or cached["input_sha256"] != legacy_inputs
        or cached["fold_seed"] != args.seed or added["fold_seed"] != args.seed
    ):
        raise ValueError("Archive and new member must use the same canonical inputs")
    settings = dict(cached["settings"])
    if settings.pop("selected_epoch") != settings["epochs"]:
        raise ValueError("Archived model must use the fixed final epoch")
    if not old_test.is_file():
        settings["test_orders"] = added["settings"]["test_orders"]
    if settings != added["settings"]:
        raise ValueError("Archival and added seed settings differ")

    oof_paths = (old_oof, args.member / "oof.npz")
    manifests = (cached, added)
    hashes = {}
    for path, manifest in zip(oof_paths, manifests, strict=True):
        digest = file_hash(path)
        if digest != manifest["output_sha256"][path.name]:
            raise ValueError(f"{path}: output hash differs")
        hashes[str(path)] = digest
    before, new = [
        read_predictions(path, inputs.ids, y=inputs.y, folds=inputs.folds, key="log_odds")
        for path in oof_paths
    ]
    base = components(inputs, args.seed)
    combined = (len(old_seeds) * before + new) / (len(old_seeds) + 1)
    scores = fixed_mix(combined, base, inputs.folds)
    paired = paired_metrics(inputs.y, inputs.folds, scores, fixed_mix(before, base, inputs.folds))
    test, combined_test = None, None
    if old_test.is_file():
        test_paths = (old_test, args.member / "test.npz")
        for path, manifest in zip(test_paths, manifests, strict=True):
            digest = file_hash(path)
            if digest != manifest["output_sha256"][path.name]:
                raise ValueError(f"{path}: output hash differs")
            hashes[str(path)] = digest
        old, extra = [read_predictions(path, inputs.sample_ids, key="log_odds") for path in test_paths]
        combined_test = (len(old_seeds) * old + extra) / (len(old_seeds) + 1)
        test_base = [read_predictions(member["test"], inputs.sample_ids) for member in members[1:]]
        test = fixed_mix(combined_test, test_base, np.zeros(len(inputs.sample_ids), dtype=np.int8))
    for member in members[1:]:
        path = member["oof"]
        hashes[str(path)] = file_hash(path)
        if test is not None:
            path = member["test"]
            hashes[str(path)] = file_hash(path)
    threshold = MIN_EXTRA_SEED_DELTA if args.seed == 42 else 0.0
    report = dict(
        fold_seed=args.seed, archived_model_seeds=old_seeds, extra_model_seed=new_seeds[0],
        model_seeds=sorted(old_seeds + new_seeds), settings=settings, paired_blend=paired,
        min_auc_gain=threshold, passes_seed_gate=paired["passes"] and paired["delta"] >= threshold,
        target_reached=paired["oof_auc"] >= TARGET_AUC, test_available=test is not None,
        source_sha256=hashes, versions=package_versions("numpy", "pandas", "scipy", "scikit-learn"),
    )
    write_run(args.output_dir, inputs, scores, test, report,
              oof_extra={"gentf_log_odds": combined},
              test_extra={"gentf_log_odds": combined_test} if test is not None else None)
    return {key: report[key] for key in ("paired_blend", "min_auc_gain", "passes_seed_gate", "target_reached")}


def calibrate(args, inputs):
    """Pool same-split GenTF calibration predictions over the CV member's seeds."""
    for fold in FOLDS:
        fit, cal, hold = inputs.split(args.seed, fold, calibration=True)
        ids = inputs.ids[np.r_[cal, hold]]
        directories = [path / f"fold{fold}" for path in args.member]
        predictions = []
        template = None
        model_seeds = []
        sources = []
        for directory in directories:
            path = directory / "predictions.npz"
            metrics = json.loads((directory / "metrics.json").read_text())
            if (
                (metrics["kind"], metrics["fold_seed"], metrics["fold"], metrics["input_sha256"])
                != ("calibration", args.seed, fold, inputs.hashes)
                or metrics["base_fit_id_sha256"] != id_hash(inputs.ids[fit])
                or metrics["calibration_id_sha256"] != id_hash(inputs.ids[cal])
                or metrics["labeled_fit_y_sha256"] != id_hash(inputs.y[fit])
                or metrics["epochs_completed"] != metrics["settings"]["epochs"]
                or metrics["output_sha256"] != file_hash(path)
                or metrics["model_seed"] in model_seeds
            ):
                raise ValueError(f"{directory}: incompatible calibration prediction")
            if template and any(metrics[key] != template[key] for key in ("settings", "semi", "field_slots")):
                raise ValueError(f"{directory}: different GenTF bag settings")
            template = metrics
            model_seeds.append(metrics["model_seed"])
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["base_fit_id"], inputs.ids[fit])
            predictions.append(load_fields(path, ids))
            sources.append(dict(directory=str(directory), model_seed=metrics["model_seed"],
                                sha256=metrics["output_sha256"]))
        logits, fields = (np.mean(arrays, axis=0) for arrays in zip(*predictions, strict=True))
        output = args.output_dir / f"fold{fold}"
        path = output / "predictions.npz"
        write_npz(path, id=ids, attrition=expit(logits), log_odds=logits,
                  field_llr=fields, base_fit_id=inputs.ids[fit])
        metrics = {key: template[key] for key in (
            "kind", "fold_seed", "fold", "input_sha256", "base_fit_id_sha256", "calibration_id_sha256",
            "labeled_fit_y_sha256", "epochs_completed", "settings", "semi", "field_slots",
        )}
        write_json(output / "metrics.json", dict(
            metrics, sources=sources, model_seeds=sorted(model_seeds), output_sha256=file_hash(path),
        ))
    return {"fold_seed": args.seed, "folds": len(FOLDS), "members": len(args.member)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    pilot_parser = commands.add_parser("pilot")
    pilot_parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    pilot_parser.add_argument("--control", type=Path, required=True)
    pilot_parser.add_argument("--masked", type=Path, required=True)
    pilot_parser.add_argument("--report", type=Path, required=True)
    assemble_parser = commands.add_parser("assemble")
    assemble_parser.add_argument("--member", type=Path, action="append", required=True)
    assemble_parser.add_argument("--previous", type=Path)
    assemble_parser.add_argument("--output-dir", type=Path, required=True)
    calibration_parser = commands.add_parser("calibrate")
    calibration_parser.add_argument("--member", type=Path, action="append", required=True)
    calibration_parser.add_argument("--output-dir", type=Path, required=True)
    imports = commands.add_parser("import-colab")
    imports.add_argument("archives", type=Path, nargs="+")
    imports.add_argument("--model-seed", type=int, default=21)
    imports.add_argument("--variant", choices=("masked", "supervised"), default="masked")
    imports.add_argument("--output-dir", type=Path, required=True)
    extra_parser = commands.add_parser("extra-seed")
    extra_parser.add_argument("--member", type=Path, required=True)
    extra_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inputs = load_inputs(args.data_dir, args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv")
    action = {"pilot": pilot, "assemble": assemble, "calibrate": calibrate,
              "import-colab": import_colab, "extra-seed": extra_seed}[args.command]
    print(json.dumps(action(args, inputs), indent=2))


if __name__ == "__main__":
    main()
