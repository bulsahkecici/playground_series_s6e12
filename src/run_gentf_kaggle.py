"""Finish the four remaining GenTF folds and score the verified blend on Kaggle."""

import argparse
import fcntl
import json
import math
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import pandas as pd

from blend_members import RUNS, test_probabilities
from compare_pipelines import ROOT
from evaluate_gentf_fold import compare
from train_reference import file_hash
from watch_kaggle import KaggleReadError, kaggle_json


COMPETITION = "playground-series-s6e12"
WORK = RUNS / ".gentf_seed42_kaggle"
STATE = WORK / "pipeline.json"
ASSEMBLED = RUNS / "gentf_seed42"
SUBMISSION = ROOT / "submissions/incumbent_75_gentf_25_rank_seed42.csv"
DESCRIPTION = "Seed42 full five-fold OOF, 75% current RealMLP blend and 25% GenTF normal ranks, fixed 20 epochs"
ZONED = ZoneInfo("Europe/Istanbul")
OUTPUTS = ("gentf_full_metrics.json", "gentf_full_val.csv", "gentf_full_test.csv")
FINISHED = {"COMPLETE", "COMPLETED"}
FAILED = {"ERROR", "FAILED", "CANCELLED", "CANCELED", "TIMED_OUT"}


def log(message):
    print(f"{datetime.now(ZONED):%Y-%m-%d %H:%M:%S %Z} {message}", flush=True)


def save(state):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(STATE)


def kaggle(*args, timeout=45):
    try:
        return subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired) as error:
        log(f"Kaggle request interrupted: {type(error).__name__}")
        return None


def kernel(fold):
    return f"bulsahkecici/s6e12-gentf-seed-42-fold-{fold}"


def fold_dir(fold):
    return RUNS / f"gentf_full_fold{fold}_seed42"


def start_fold(fold, state):
    entry = state["folds"][str(fold)]
    entry.update(launch_uncertain=True, missing_checks=0)
    save(state)
    result = kaggle("kernels", "push", "-p", str(WORK / f"fold{fold}"),
                    "--timeout", "6600", "--accelerator", "NvidiaTeslaT4")
    if result is None:
        return False
    output = result.stdout + result.stderr
    pushed = re.search(r"Kernel version (\d+) successfully pushed.*https://www\.kaggle\.com/code/([^\s]+)", output)
    if pushed and pushed[2] == kernel(fold):
        entry.update(version=int(pushed[1]), status="SUBMITTED", launch_uncertain=False)
        save(state)
        log(f"Fold {fold} submitted as version {pushed[1]}")
        return True
    log(f"Fold {fold} launch response: {output.strip()}")
    if "Maximum batch GPU session count" in output or "projected to exceed" in output.lower():
        entry["launch_uncertain"] = False
        save(state)
    return False


def collect_fold(fold, version):
    destination = fold_dir(fold)
    with TemporaryDirectory(prefix=f".gentf_fold{fold}-", dir=RUNS) as directory:
        temp = Path(directory)
        download = temp / "export"
        download.mkdir()
        result = kaggle("kernels", "output", f"{kernel(fold)}/{version}", "-p", str(download),
                        "--force", "-q", timeout=120)
        if result is None or result.returncode != 0 or not all((download / name).is_file() for name in OUTPUTS):
            log(f"Fold {fold} output is not yet downloadable")
            return None
        metrics = json.loads((download / OUTPUTS[0]).read_text())
        if (metrics["fold_seed"], metrics["fold"], metrics["settings"]["test_orders"]) != (42, fold, 16):
            raise ValueError(f"Fold {fold} output has unexpected metadata")
        comparison = compare(download)
        (download / "marginal_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        shutil.copy2(WORK / f"fold{fold}/gentf_full_fold.ipynb", download / "notebook.ipynb")
        download.rename(destination)
    log(f"Fold {fold} validated and archived")
    return comparison


def advance_folds(state):
    active = 0
    pending = []
    for fold in range(1, 5):
        if (fold_dir(fold) / "marginal_comparison.json").is_file():
            continue
        entry = state["folds"][str(fold)]
        if not entry.get("version") and not entry.get("launch_uncertain"):
            pending.append(fold)
            continue
        result = kaggle("kernels", "status", kernel(fold))
        status = re.search(r"KernelWorkerStatus\.([A-Z_]+)", result.stdout + result.stderr) if result else None
        if not status:
            if entry.get("launch_uncertain") and result and "404 Client Error" in result.stdout + result.stderr:
                entry["missing_checks"] = entry.get("missing_checks", 0) + 1
                if entry["missing_checks"] >= 3:
                    entry["launch_uncertain"] = False
                save(state)
            active += 1
            continue
        if entry.get("launch_uncertain"):
            # An acknowledged first version can be recovered from the unique kernel slug.
            entry.update(version=1, launch_uncertain=False)
        if entry.get("status") != status[1]:
            entry["status"] = status[1]
            save(state)
            log(f"Fold {fold} {status[1]}")
        if status[1] in FINISHED:
            collect_fold(fold, entry["version"])
        elif status[1] in FAILED:
            detail = (result.stdout + result.stderr).strip()
            raise RuntimeError(f"Fold {fold} requires diagnosis: {detail}")
        else:
            active += 1
    for fold in pending[:max(0, 2 - active)]:
        if not start_fold(fold, state):
            break
    return all((fold_dir(fold) / "marginal_comparison.json").is_file() for fold in range(5))


def assemble():
    if not ASSEMBLED.exists():
        command = [sys.executable, str(ROOT / "src/assemble_gentf.py"), "--output-dir", str(ASSEMBLED)]
        for fold in range(5):
            command.extend(("--fold-dir", str(fold_dir(fold))))
        subprocess.run(command, cwd=ROOT, check=True)
    return json.loads((ASSEMBLED / "metrics.json").read_text())


def advance_submission(report, state):
    if not math.isfinite(report["delta"]) or report["delta"] <= 0:
        state.update(outcome="no_oof_gain", oof_delta=report["delta"])
        save(state)
        log(f"Full OOF delta {report['delta']:+.9f}. Submission gate did not pass.")
        return True
    try:
        submissions, _ = kaggle_json("kaggle", "competitions", "submissions", COMPETITION, "--page-size", "50")
    except KaggleReadError as error:
        log(f"Submission check unavailable: {error}")
        return False
    matching = [row for row in submissions if row["description"] == DESCRIPTION and row["fileName"] == SUBMISSION.name]
    if matching:
        row = matching[0]
        if state.get("submission") != row:
            state["submission"] = row
            save(state)
            log(f"Submission {row['ref']} {row['status']} public AUC {row.get('publicScore') or 'pending'}")
        status = row["status"].rsplit(".", 1)[-1]
        if status in FAILED:
            raise RuntimeError(f"Scoring failed for submission {row['ref']}")
        if status not in FINISHED or not row.get("publicScore"):
            return False
        state.update(outcome="scored", oof_delta=report["delta"])
        save(state)
        return True
    if state.get("upload_started"):
        return False
    source = ASSEMBLED / "submission.csv"
    sample_ids = pd.Index(pd.read_csv(ROOT / "data/sample_submission.csv", usecols=["id"])["id"])
    test_probabilities(source, sample_ids)
    hash_of_source = file_hash(source)
    if hash_of_source != report["output_sha256"]["submission.csv"]:
        raise ValueError("The submission CSV differs from the audited output hash")
    if not SUBMISSION.exists():
        temporary = SUBMISSION.with_suffix(".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(SUBMISSION)
    if file_hash(SUBMISSION) != hash_of_source:
        raise ValueError("Existing submission CSV differs from the validated blend")
    state.update(upload_started=datetime.now(ZONED).isoformat(), submission_sha256=hash_of_source)
    save(state)
    pushed = kaggle("competitions", "submit", COMPETITION, "-f", str(SUBMISSION), "-m", DESCRIPTION, "-q", timeout=150)
    if pushed is not None:
        log(f"Kaggle submission response: {(pushed.stdout + pushed.stderr).strip()}")
    return False


def run(existing_folds):
    if STATE.exists():
        state = json.loads(STATE.read_text())
    else:
        entries = {str(fold): {"version": 1} if fold in existing_folds else {} for fold in range(1, 5)}
        state = {"folds": entries}
        save(state)
    for _ in range(480):
        if state.get("outcome") or (advance_folds(state) and advance_submission(assemble(), state)):
            return
        time.sleep(60)
    raise SystemExit("GenTF collection window expired. Consult the saved pipeline state.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-fold", type=int, action="append", choices=range(1, 5), default=[])
    args = parser.parse_args()
    with (WORK / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("The GenTF runner is already active.") from None
        run(args.existing_fold)


if __name__ == "__main__":
    main()
