"""Prepare and run the Colab fixed-order GenTF comparison."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from run_gentf_cuda import COMPETITION_HASHES
from run_gentf_mps import METRICS, TEST, VALIDATION, compile_bundle, replace_once, sha256


ROOT = Path(__file__).resolve().parents[1]
MODEL_SEED = 31
WEIGHT = 0.10
PILOT = ((7, 0), (7, 2))
SEED7_REMAINDER = ((7, 1), (7, 3), (7, 4))
SEED42 = tuple((42, fold) for fold in range(5))
JOBS = PILOT + SEED7_REMAINDER + SEED42
DRIVERS = (
    "monthly_income", "overtime_hours_per_week", "years_at_company",
    "perceived_ai_job_risk", "manager_support_score", "engagement_score", "burnout_score",
)
FIXED_PARAMETERS = {"EPOCHS": 10, "DIM": 192, "LAYERS": 4, "HEADS": 6, "VAL_ORDERS": 1, "TEST_ORDERS": 1}


def digest(values):
    import hashlib

    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def job_name(seed, fold):
    return f"seed{seed}_fold{fold}"


def bundle_name(seed, fold):
    return f"bundles/{job_name(seed, fold)}.ipynb"


def ranks(values):
    return ndtri((rankdata(values) - 0.5) / len(values))


def make_bundle(template, seed, fold, ids, folds, test_ids, order):
    notebook = deepcopy(template)
    notebook["cells"][0]["source"] = [
        "# S6E12 fixed context-first GenTF\n",
        "10 fixed epochs with the local GenTF tokenizer and a predeclared field order.\n",
    ]
    hold = folds == fold
    hashes = {
        "train_id": digest(ids), "folds": digest(folds), "test_id": digest(test_ids),
        f"fold{fold}_fit_id": digest(ids[~hold]), f"fold{fold}_val_id": digest(ids[hold]),
    }
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    config = "".join(cells[0]["source"])
    settings = {
        **FIXED_PARAMETERS, "FOLD_SEED": seed, "FOLD": fold,
        "MODEL_SEED": MODEL_SEED, "SCORE_TEST": seed == 42,
    }
    for key, value in settings.items():
        config, count = re.subn(rf"(?m)^{key} = [^\r\n]+$", f"{key} = {value!r}", config)
        if count != 1:
            raise ValueError(f"Expected one canonical setting for {key}.")
    config, count = re.subn(r"(?ms)^EXPECTED_HASHES = \{.*?^\}", "EXPECTED_HASHES = " + json.dumps(hashes, indent=4), config)
    if count != 1:
        raise ValueError("Expected one canonical input digest block.")
    config = replace_once(config, "EXPECTED_HASHES = ", f"FIXED_FIELDS = {order!r}\nEXPECTED_HASHES = ")
    source = "".join(cells[2]["source"])
    start = source.index("def random_orders(")
    end = source.index("\n\nclass GenTF", start)
    source = source[:start] + '''if len(FIXED_FIELDS) != NF or set(FIXED_FIELDS) != set(features):
    raise ValueError("Fixed order must cover every feature once.")
order_slots = [slot for field in FIXED_FIELDS for slot in field_slots[features.index(field)]]
if sorted(order_slots) != list(range(NS)):
    raise ValueError("Fixed order must cover every token slot once.")
FIXED_SLOTS = torch.as_tensor(order_slots, dtype=torch.long, device=DEVICE)
print("Fixed field order", ", ".join(FIXED_FIELDS), flush=True)


def fixed_orders(size, generator=None):
    return FIXED_SLOTS.expand(size, -1)
''' + source[end:]
    cells[0]["source"] = config.splitlines(keepends=True)
    cells[2]["source"] = source.splitlines(keepends=True)
    train_source = "".join(cells[3]["source"])
    cells[3]["source"] = train_source.replace("random_orders(", "fixed_orders(").splitlines(keepends=True)
    export = replace_once(
        "".join(cells[4]["source"]), '"vocabulary":', '"field_order": FIXED_FIELDS,\n    "vocabulary":',
    )
    cells[4]["source"] = export.splitlines(keepends=True)
    for cell in cells:
        cell["outputs"] = []
        cell["execution_count"] = None
    return notebook


def prepare(package):
    template = json.loads((ROOT / "notebooks/gentf_full_fold.ipynb").read_text())
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(ROOT / "data/test.csv", usecols=["id"])
    ids, test_ids = train.id.to_numpy(), test.id.to_numpy()
    features = pd.read_csv(ROOT / "data/test.csv", nrows=0).columns.drop("id")
    if not set(DRIVERS).issubset(features):
        raise ValueError("Competition data is missing a fixed-order field.")
    order = [name for name in features if name not in DRIVERS] + list(DRIVERS)
    baseline = ROOT / "artifacts/runs"
    paths = {
        **{f"data/{name}": ROOT / "data" / name for name in ("train.csv", "test.csv", "sample_submission.csv")},
        **{f"src/{name}": ROOT / "src" / name for name in (
            "fixed_order_experiment.py", "run_gentf_cuda.py", "run_gentf_mps.py",
        )},
        **{f"reference/seed{seed}.npz": baseline / f"gentf_bag_seed{seed}/alternative/oof.npz" for seed in (7, 42)},
        "reference/submission.csv": baseline / "gentf_bag_seed42/alternative/submission.csv",
    }
    saved = {}
    for seed in (7, 42):
        frame = pd.read_csv(ROOT / f"artifacts/folds/stratified5_seed{seed}.csv")
        np.testing.assert_array_equal(frame.id, ids)
        with np.load(paths[f"reference/seed{seed}.npz"]) as reference:
            np.testing.assert_array_equal(reference["id"], ids)
            np.testing.assert_array_equal(reference["y"], train.attrition.eq("Yes"))
            np.testing.assert_array_equal(reference["fold"], frame.fold)
        saved[seed] = frame.fold.to_numpy()

    package.parent.mkdir(parents=True, exist_ok=True)
    temporary = package.with_suffix(".part")
    with TemporaryDirectory() as scratch:
        for seed, fold in JOBS:
            name = bundle_name(seed, fold)
            bundle = Path(scratch) / Path(name).name
            write_json(bundle, make_bundle(template, seed, fold, ids, saved[seed], test_ids, order))
            settings, _ = compile_bundle(bundle)
            if settings != {"FOLD_SEED": seed, "FOLD": fold, "MODEL_SEED": MODEL_SEED, "EPOCHS": 10, "SCORE_TEST": seed == 42}:
                raise ValueError(f"Unexpected generated fold settings {name}.")
            paths[name] = bundle
        hashes = {name: sha256(path) for name, path in paths.items()}
        for name, expected in COMPETITION_HASHES.items():
            if hashes[f"data/{name.removesuffix('_sha256')}.csv"] != expected:
                raise ValueError(f"Unexpected competition data {name}.")
        try:
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
                for name, path in paths.items():
                    archive.write(path, name)
                archive.writestr("inputs.json", json.dumps({"sha256": hashes, "order": order}))
            temporary.replace(package)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Prepared {package} ({len(paths)} hash-checked inputs)", flush=True)


def load_reference(work, seed):
    with np.load(work / f"reference/seed{seed}.npz") as reference:
        return tuple(reference[name] for name in ("id", "y", "fold", "attrition"))


def comparison(labels, baseline, member):
    before = float(roc_auc_score(labels, baseline))
    after = float(roc_auc_score(labels, (1 - WEIGHT) * ranks(baseline) + WEIGHT * ranks(member)))
    return {"baseline_auc": before, "blend_auc": after, "delta": after - before}


def read_fold(work, seed, fold, inputs):
    directory = work / "outputs" / job_name(seed, fold)
    finish = json.loads((directory / "finished").read_text())
    expected_files = {METRICS, VALIDATION} | ({TEST} if seed == 42 else set())
    if set(finish["sha256"]) != expected_files or any(
        sha256(directory / name) != expected for name, expected in finish["sha256"].items()
    ):
        raise ValueError(f"Output files or hashes differ for {directory.name}.")
    expected_fingerprint = {
        **COMPETITION_HASHES, "device": "cuda", "notebook_sha256": inputs["sha256"][bundle_name(seed, fold)],
    }
    if any(finish["fingerprint"].get(name) != value for name, value in expected_fingerprint.items()):
        raise ValueError(f"Output fingerprints differ for {directory.name}.")
    metrics = json.loads((directory / METRICS).read_text())
    expected = (seed, fold, MODEL_SEED, inputs["order"])
    if (metrics["fold_seed"], metrics["fold"], metrics["model_seed"], metrics["field_order"]) != expected:
        raise ValueError(f"Output records a different fixed-order experiment {directory.name}.")
    fitting = metrics["settings"]
    settings = (fitting["epochs"], fitting["selected_epoch"], fitting["width"], fitting["layers"], fitting["heads"],
                fitting["validation_orders"], fitting["test_orders"])
    losses = np.asarray(metrics["train_loss_by_epoch"])
    if settings != (10, 10, 192, 4, 6, 1, int(seed == 42)) or losses.shape != (10,) or not np.isfinite(losses).all():
        raise ValueError(f"Training schedule differs for {directory.name}.")
    ids, y, folds, baseline = load_reference(work, seed)
    held = folds == fold
    table = pd.read_csv(directory / VALIDATION, float_precision="round_trip")
    for column, expected in (("id", ids), ("target", y), ("fold", folds)):
        np.testing.assert_array_equal(table[column], expected[held])
    member = table.log_odds.to_numpy()
    auc = float(roc_auc_score(y[held], member))
    if not np.isfinite(member).all() or abs(auc - metrics["auc"]) > 1e-12:
        raise ValueError(f"Fold AUC differs for {directory.name}.")
    result = comparison(y[held], baseline[held], member)
    result.update({"member_auc": auc, "rows": len(member), "gpu": metrics["gpu"], "train_seconds": metrics["train_seconds"]})
    return member, result


def run_fold(work, seed, fold, inputs):
    directory = work / "outputs" / job_name(seed, fold)
    if not (directory / "finished").is_file():
        directory.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable, "-u", str(work / "src/run_gentf_cuda.py"),
            "--bundle", str(work / bundle_name(seed, fold)), "--data-dir", str(work / "data"),
            "--output-dir", str(directory),
        ]
        print(f"Starting {directory.name}", flush=True)
        with (directory / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as worker:
                for line in worker.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                if worker.wait():
                    raise RuntimeError(f"GenTF worker failed. See {directory / 'worker.log'}.")
    _, record = read_fold(work, seed, fold, inputs)
    print(f"{directory.name} / AUC {record['member_auc']:.9f} / paired gain {record['delta']:+.9f}", flush=True)
    return record


def summarize_seed(work, seed, inputs):
    _, labels, folds, baseline = load_reference(work, seed)
    members = np.empty(len(labels), dtype=np.float64)
    records = []
    for fold in range(5):
        member, report = read_fold(work, seed, fold, inputs)
        members[folds == fold] = member
        records.append(report)
    result = comparison(labels, baseline, members)
    result["folds"] = records
    result["positive_folds"] = sum(record["delta"] > 0 for record in records)
    return result


def build_candidate(work):
    sample = pd.read_csv(work / "data/sample_submission.csv")
    test_ids = pd.read_csv(work / "data/test.csv", usecols=["id"])["id"]
    baseline = pd.read_csv(work / "reference/submission.csv", float_precision="round_trip")
    np.testing.assert_array_equal(sample.id, test_ids)
    np.testing.assert_array_equal(baseline.id, sample.id)
    scores = []
    for _, fold in SEED42:
        table = pd.read_csv(work / "outputs" / job_name(42, fold) / TEST, float_precision="round_trip")
        np.testing.assert_array_equal(table.id, sample.id)
        if not table.fold.eq(fold).all() or not np.isfinite(table.log_odds).all():
            raise ValueError(f"Invalid test scores in fold {fold}.")
        scores.append(table.log_odds.to_numpy())
    blend = ndtr((1 - WEIGHT) * ranks(baseline.attrition) + WEIGHT * ranks(np.mean(scores, axis=0)))
    output = work / "outputs"
    temporary = output / "submission.tmp"
    sample.assign(attrition=blend).to_csv(temporary, index=False)
    temporary.replace(output / "submission.csv")


def snapshot(work, archive, report):
    output = work / "outputs"
    write_json(output / "report.json", report)
    temporary = archive.with_suffix(".part")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as package:
            for file in sorted(output.rglob("*")):
                if file.is_file() and (file.name in {METRICS, TEST, VALIDATION, "finished", "worker.log", "report.json", "submission.csv"}):
                    package.write(file, file.relative_to(output))
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)


def run(work, archive):
    inputs = json.loads((work / "inputs.json").read_text())
    for name, expected in inputs["sha256"].items():
        if sha256(work / name) != expected:
            raise ValueError(f"Input hash differs for {name}.")
    report = {"weight": WEIGHT, "pilots": {}, "splits": {}, "stage": "pilot", "field_order": inputs["order"]}
    for seed, fold in PILOT:
        report["pilots"][str(fold)] = run_fold(work, seed, fold, inputs)
        snapshot(work, archive, report)
    if not all(result["delta"] > 0 for result in report["pilots"].values()):
        report["stage"] = "pilot_did_not_pass"
    else:
        for seed, fold in SEED7_REMAINDER:
            run_fold(work, seed, fold, inputs)
            snapshot(work, archive, report)
        result = summarize_seed(work, 7, inputs)
        report["splits"]["7"] = result
        if result["delta"] <= 0 or result["positive_folds"] < 4:
            report["stage"] = "seed7_did_not_pass"
        else:
            report["stage"] = "seed42_validation"
            for seed, fold in SEED42:
                run_fold(work, seed, fold, inputs)
                snapshot(work, archive, report)
            result = summarize_seed(work, 42, inputs)
            report["splits"]["42"] = result
            report["stage"] = "seed42_did_not_pass"
            if result["delta"] > 0 and result["positive_folds"] >= 4:
                build_candidate(work)
                report["stage"] = "candidate_ready"
                report["submission_sha256"] = sha256(work / "outputs/submission.csv")
    snapshot(work, archive, report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("package", type=Path)
    launch = sub.add_parser("run")
    launch.add_argument("work", type=Path)
    launch.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.package)
    else:
        run(args.work, args.archive)


if __name__ == "__main__":
    main()
