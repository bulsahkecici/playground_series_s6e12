"""Run the private Kaggle GenTF seed experiment and assemble its verified OOF exports."""

import argparse
import fcntl
import json
import re
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from assemble_gentf import rank_diversity
from blend_members import test_probabilities
from evaluate_gentf_fold import compare, digest
from gentf_kaggle_pair import make_pair_bundle
from run_gentf_kaggle import COMPETITION, FAILED, FINISHED, RUNS, ROOT, kaggle, log
from train_reference import file_hash


WORK = RUNS / ".gentf_validation"
STATE = WORK / "pipeline.json"
COLAB_ONLY = WORK / "colab_only"
NOTEBOOK = "gentf_full_fold.ipynb"
JOBS = [(42, 22, fold) for fold in range(5)] + [
    (7, model, fold) for fold in range(5) for model in (21, 22) if (model, fold) != (21, 0)
]


def slug(job):
    split, model, fold = job
    return f"s6e12-gentf-s{split}-m{model}-fold-{fold}"


def destination(job):
    split, model, fold = job
    suffix = f"_model{model}" if model != 21 else ""
    return RUNS / f"gentf_full_fold{fold}_seed{split}{suffix}"


def done(job):
    return (destination(job) / "marginal_comparison.json").is_file()


def write_json(path, value):
    update = path.with_suffix(".tmp")
    update.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    update.replace(path)


def prepare():
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
    test = pd.read_csv(ROOT / "data/test.csv", usecols=["id"])
    notebook = json.loads((ROOT / "notebooks" / NOTEBOOK).read_text())
    config = "".join(notebook["cells"][1]["source"])
    for split in (42, 7):
        saved = pd.read_csv(ROOT / f"artifacts/folds/stratified5_seed{split}.csv")
        np.testing.assert_array_equal(train.id, saved.id)
        assignments = StratifiedKFold(5, shuffle=True, random_state=split).split(train.id, train.attrition.eq("Yes"))
        for fold, (fit, held) in enumerate(assignments):
            np.testing.assert_array_equal(held, np.flatnonzero(saved.fold.to_numpy() == fold))
            hashes = {"train_id": digest(train.id), "folds": digest(saved.fold), "test_id": digest(test.id),
                      f"fold{fold}_fit_id": digest(train.id.iloc[fit]), f"fold{fold}_val_id": digest(train.id.iloc[held])}
            for job in (candidate for candidate in JOBS if candidate[0] == split and candidate[2] == fold):
                _, model, _ = job
                # The training and evaluation cells remain identical to the verified first GenTF run.
                variant = config
                for key, value in {"FOLD_SEED": split, "FOLD": fold, "MODEL_SEED": model, "SCORE_TEST": split == 42}.items():
                    variant, count = re.subn(rf"(?m)^{key} = [^\r\n]+$", f"{key} = {value!r}", variant)
                    if count != 1:
                        raise ValueError(f"Cannot locate exactly one {key} setting in {NOTEBOOK}")
                variant, count = re.subn(r"(?ms)^EXPECTED_HASHES = \{.*?^\}",
                                         f"EXPECTED_HASHES = {json.dumps(hashes, indent=4)}", variant)
                if count != 1:
                    raise ValueError(f"Cannot locate saved split digests in {NOTEBOOK}")
                if model == 22:
                    variant = variant.replace('"published_output_member": "gtf_big_s21"',
                                              '"published_output_member": "gtf_big_s22"')
                title = f"S6E12 GenTF S{split} M{model} Fold {fold}"
                notebook["cells"][0]["source"] = [f"# {title}\n", "\n", "Fixed 20-epoch GenTF.\n",
                    "Recipe adapted from the [CC0 source](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts).\n"]
                notebook["cells"][1]["source"] = variant.splitlines(keepends=True)
                for cell in (cell for cell in notebook["cells"] if cell["cell_type"] == "code"):
                    compile("".join(cell["source"]), NOTEBOOK, "exec")
                    cell["outputs"] = []
                    cell["execution_count"] = None
                folder = WORK / slug(job)
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / NOTEBOOK, notebook)
                write_json(folder / "kernel-metadata.json", {
                    "id": f"bulsahkecici/{slug(job)}", "title": title, "code_file": NOTEBOOK,
                    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
                    "enable_internet": False, "competition_sources": [COMPETITION],
                    "dataset_sources": [], "kernel_sources": [], "model_sources": [],
                })


def launch(name, entry, state):
    notebook = f"bulsahkecici/{name}"
    entry.update(requested=True, missing=0)
    write_json(STATE, state)
    result = kaggle("kernels", "push", "-p", str(WORK / name), "--timeout", "6600", "--accelerator", "NvidiaTeslaT4")
    output = result.stdout + result.stderr if result else ""
    accepted = re.search(r"Kernel version (\d+) successfully pushed.*https://www\.kaggle\.com/code/([^\s]+)", output)
    if accepted and accepted[2] == notebook:
        entry.update(version=int(accepted[1]), status="SUBMITTED")
        write_json(STATE, state)
        log(f"{name} submitted, version {entry['version']}")
        return True
    if "Maximum batch GPU session count" in output or "projected to exceed" in output.lower():
        entry["requested"] = False
        write_json(STATE, state)
    log(f"{name} launch unconfirmed: {output.strip()}")
    return False


def archive(job, export):
    split, model, fold = job
    name = slug(job)
    metrics = json.loads((export / "gentf_full_metrics.json").read_text())
    if (metrics["fold_seed"], metrics["model_seed"], metrics["fold"], metrics["settings"]["test_orders"]) != (
        split, model, fold, 16 if split == 42 else 0,
    ):
        raise ValueError(f"Unexpected model metadata in {name}")
    paired = compare(export)
    write_json(export / "marginal_comparison.json", paired)
    shutil.copy2(WORK / name / NOTEBOOK, export / "notebook.ipynb")
    export.rename(destination(job))
    log(f"{name} validated, AUC {paired['gentf_auc']:.9f}")


def output_names(job):
    names = ["gentf_full_metrics.json", "gentf_full_val.csv"]
    if job[0] == 42:
        names.append("gentf_full_test.csv")
    return names


def archive_worker(job, stage):
    name = slug(job)
    hashes = json.loads((stage / "finished").read_text())["sha256"]
    with TemporaryDirectory(prefix=f".{name}-worker-", dir=RUNS) as directory:
        export = Path(directory) / "export"
        export.mkdir()
        for filename in output_names(job):
            if hashes.get(filename) != file_hash(stage / filename):
                raise ValueError(f"The verified worker output changed for {name}: {filename}")
            shutil.copy2(stage / filename, export / filename)
        worker_log = stage / "worker.log"
        if worker_log.is_file():
            shutil.copy2(worker_log, export / "worker.log")
        archive(job, export)


def import_colab(package):
    with ZipFile(package) as source:
        entries = set(source.namelist())
        matching = [job for job in JOBS if f"{slug(job)}/finished" in entries]
        if not matching:
            raise ValueError("The Colab archive contains no known completed fold")
        with TemporaryDirectory(prefix=".colab-import-", dir=RUNS) as directory:
            for job in matching:
                if done(job):
                    log(f"{slug(job)} is already archived")
                    continue
                name = slug(job)
                stage = Path(directory) / name
                stage.mkdir()
                filenames = [*output_names(job), "finished"]
                if f"{name}/worker.log" in entries:
                    filenames.append("worker.log")
                for filename in filenames:
                    with source.open(f"{name}/{filename}") as data, (stage / filename).open("wb") as output:
                        shutil.copyfileobj(data, output)
                archive_worker(job, stage)


def collect(name, jobs, entry):
    with TemporaryDirectory(prefix=f".{name}-", dir=RUNS) as directory:
        download = Path(directory) / "download"
        download.mkdir()
        kernel = f"bulsahkecici/{name}/{entry.get('version', 1)}"
        result = kaggle("kernels", "output", kernel, "-p", str(download), "-q", "--force", timeout=120)
        if result and not result.returncode:
            if "jobs" not in entry and all((download / filename).is_file() for filename in output_names(jobs[0])):
                archive(jobs[0], download)
                return
            package = download / "gentf_pair.zip"
            if "jobs" in entry and package.is_file():
                with ZipFile(package) as source:
                    names = set(source.namelist())
                    for job in jobs:
                        child = slug(job)
                        expected = [(f"{child}/{filename}", filename) for filename in output_names(job)]
                        if not all(key in names for key, _ in expected):
                            continue
                        export = Path(directory) / child
                        export.mkdir()
                        for key, filename in expected:
                            with source.open(key) as contents, (export / filename).open("wb") as target:
                                shutil.copyfileobj(contents, target)
                        archive(job, export)
                return
    log(f"{name} output is not yet downloadable")


def retry_pair(jobs, entry, state):
    entry.update(requested=False, paired_failure=True)
    for job in jobs:
        state.setdefault(slug(job), {})["single_only"] = True
    write_json(STATE, state)


def prepare_finalists():
    reports = {split: RUNS / f"gentf_bag_seed{split}" for split in (42, 7)}
    destination = reports[42] / "finalists.json"
    if destination.is_file():
        return
    families = {"submitted_control": "control", "gentf_bag_25": ".", "gentf_bag_60": "alternative"}
    comparisons = {}
    candidates = {}
    actual = ROOT / "submissions/incumbent_75_gentf_25_rank_seed42.csv"
    sample_ids = pd.Index(pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["id"])["id"])
    for name, folder in families.items():
        auc = {}
        directory = reports[42] / folder
        csv = directory / "submission.csv"
        for split, location in reports.items():
            metric = json.loads((location / folder / "metrics.json").read_text())
            if metric["fold_seed"] != split:
                raise ValueError(f"Unexpected case split {split} for {name}")
            auc[split] = metric["oof_auc"]
            if split == 42 and file_hash(csv) != metric["output_sha256"]["submission.csv"]:
                raise ValueError(f"Invalid finalist fingerprint for {name}")
        if name == "submitted_control" and file_hash(actual) != file_hash(csv):
            raise ValueError("The control differs from the completed public submission")
        candidates[name] = test_probabilities(csv, sample_ids)
        comparisons[name] = {"oof_auc": auc, "csv": str(csv), "sha256": file_hash(csv)}
    baseline = comparisons["submitted_control"]["oof_auc"]
    for metric in comparisons.values():
        gains = {split: score - baseline[split] for split, score in metric["oof_auc"].items()}
        metric.update(delta_vs_control=gains, minimum_gain=min(gains.values()))
    ordered = sorted(comparisons, key=lambda name: -comparisons[name]["minimum_gain"])
    primary = ordered[0]
    alternate = next((name for name in ordered[1:] if comparisons[name]["minimum_gain"] >= 0), None)
    result = {"selection_rule": "maximum minimum paired AUC gain across the two saved fold splits",
              "primary": primary, "alternate": alternate, "candidates": comparisons}
    if alternate is not None:
        result["finalist_test_rank_diversity"] = rank_diversity(candidates[primary], candidates[alternate])
    write_json(destination, result)
    log(f"Finalist metrics and CSV checks recorded in {destination}")


def has_ac_power():
    try:
        battery = subprocess.run(["/usr/bin/pmset", "-g", "batt"], text=True, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "'AC Power'" in battery.stdout


def advance_local(state, process):
    entry = state.setdefault("_mps", {})
    name = entry.get("job")
    if name is None or (process is not None and process.poll() is None):
        return process
    job = next(job for job in JOBS if slug(job) == name)
    stage = WORK / "local" / name
    if (stage / "finished").is_file():
        archive_worker(job, stage)
        entry.clear()
        write_json(STATE, state)
        return None
    if process is not None and process.returncode != 75:
        log(f"{name} local worker exited with {process.returncode}. Check {stage / 'worker.log'}.")
        entry.clear()
        entry["disabled"] = True
        write_json(STATE, state)
        return None
    if not has_ac_power():
        return None
    stage.mkdir(parents=True, exist_ok=True)
    with (stage / "worker.log").open("a", encoding="utf-8") as output:
        process = subprocess.Popen([sys.executable, "-u", str(ROOT / "src/run_gentf_mps.py"),
                                    "--bundle", str(WORK / name / NOTEBOOK), "--output-dir", str(stage)],
                                   cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
    log(f"{name} started on Apple MPS while on AC power")
    return process


def assemble_existing():
    for split in (42, 7):
        output = RUNS / f"gentf_bag_seed{split}"
        if not output.is_dir() and all(done(job) for job in JOBS if job[0] == split):
            subprocess.run([sys.executable, str(ROOT / "src/assemble_gentf.py"), "--fold-seed", str(split),
                            "--bag", "--output-dir", str(output)], cwd=ROOT, check=True)
    if all((RUNS / f"gentf_bag_seed{split}/metrics.json").is_file() for split in (42, 7)):
        prepare_finalists()
        return True
    return False


def advance(state, process):
    process = advance_local(state, process)
    available = {slug(job): job for job in JOBS if not done(job)}
    local = state["_mps"]
    assigned = {local["job"]} if "job" in local else set()
    active = 0
    for name, entry in list(state.items()):
        if not entry.get("requested"):
            continue
        jobs = [available[child] for child in entry.get("jobs", [name]) if child in available]
        if not jobs:
            continue
        assigned.update(slug(job) for job in jobs)
        result = kaggle("kernels", "status", f"bulsahkecici/{name}")
        response = result.stdout + result.stderr if result else ""
        match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", response)
        if not match:
            if "404 Client Error" in response and not entry.get("version"):
                entry["missing"] += 1
                if entry["missing"] >= 3:
                    entry["requested"] = False
                write_json(STATE, state)
            active += 1
            continue
        if entry.get("status") != match[1]:
            entry["status"] = match[1]
            write_json(STATE, state)
            log(f"{name} {match[1]}")
        if match[1] in FINISHED:
            collect(name, jobs, entry)
            missing = [job for job in jobs if not done(job)]
            if "jobs" in entry and missing:
                entry["missing_exports"] = entry.get("missing_exports", 0) + 1
                if entry["missing_exports"] >= 3:
                    retry_pair(missing, entry, state)
                write_json(STATE, state)
        elif match[1] in FAILED:
            if "jobs" in entry:
                retry_pair(jobs, entry, state)
                log(f"{name} failed. Its remaining folds will run in separate notebooks.")
            elif not entry.get("reported_failure"):
                log(f"{name} requires diagnosis: {response.strip()}")
                entry["reported_failure"] = True
                write_json(STATE, state)
        else:
            active += 1
    pending = [name for name in available if name not in assigned and not done(available[name])]
    for _ in range(max(0, 2 - active)):
        if not pending:
            break
        first = pending.pop(0)
        entry = state.setdefault(first, {})
        name = first
        if pending and not entry.get("single_only") and not state.get(pending[0], {}).get("single_only"):
            second = pending.pop(0)
            ids = [f"s{split}m{model}f{fold}" for split, model, fold in (available[first], available[second])]
            name = "s6e12-gentf-pair-" + "-".join(ids)
            entry = state.setdefault(name, {"jobs": [first, second]})
            make_pair_bundle(WORK, first, second, name)
        if not launch(name, entry, state):
            break
    if pending and not local and has_ac_power() and (ROOT / "src/run_gentf_mps.py").is_file():
        local["job"] = pending[0]
        write_json(STATE, state)
        process = advance_local(state, process)
    return assemble_existing(), process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Generate the notebook bundles before dispatching")
    parser.add_argument("--import-colab", type=Path, help="Verify and archive a completed Colab export ZIP")
    parser.add_argument("--assemble-existing", action="store_true", help="Assemble completed local exports without dispatching")
    args = parser.parse_args()
    if args.import_colab is not None:
        import_colab(args.import_colab)
        assemble_existing()
        return
    if args.assemble_existing:
        assemble_existing()
        return
    if COLAB_ONLY.is_file():
        parser.error("Training provider is Colab. Use --import-colab or --assemble-existing for completed exports.")
    WORK.mkdir(exist_ok=True)
    with (WORK / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The GenTF validation runner is already active.") from None
        if args.prepare:
            prepare()
        if not all((WORK / slug(job) / NOTEBOOK).is_file() for job in JOBS):
            parser.error("Run with --prepare to generate the private notebook bundles")
        state = json.loads(STATE.read_text()) if STATE.is_file() else {}
        process = None
        while True:
            finished, process = advance(state, process)
            if finished:
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
