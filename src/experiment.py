"""Shared data, split and artifact contracts for the S6E12 experiments."""

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/runs"
FOLDS = range(5)
SEEDS = (42, 7)
TARGET_AUC = 0.8378


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def package_versions(*packages):
    return {name: importlib.metadata.version(name) for name in packages}


def positions(ids, expected, source):
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) != len(expected):
        raise ValueError(f"{source}: expected {len(expected)} integer IDs")
    index = pd.Index(ids)
    if not index.is_unique:
        raise ValueError(f"{source}: duplicate IDs")
    lookup = index.get_indexer(expected)
    if (lookup < 0).any():
        raise ValueError(f"{source}: missing IDs")
    return lookup


def checked(values, count, source, *, probability=True):
    values = np.asarray(values)
    if values.ndim not in (1, 2) or values.shape[0] != count or not np.isfinite(values).all():
        raise ValueError(f"{source}: invalid prediction shape or non-finite values")
    if probability and ((values < 0).any() or (values > 1).any()):
        raise ValueError(f"{source}: probabilities outside [0, 1]")
    return values


@dataclass(frozen=True)
class Inputs:
    ids: np.ndarray
    y: np.ndarray
    folds: np.ndarray
    test_ids: np.ndarray
    sample_ids: np.ndarray
    hashes: dict
    train: pd.DataFrame | None
    test: pd.DataFrame | None

    def split(self, seed, fold, calibration=False):
        if fold not in FOLDS or seed not in SEEDS:
            raise ValueError("Expected saved seed 42 or 7 and fold 0 through 4")
        held = np.flatnonzero(self.folds == fold)
        outer_train = np.flatnonzero(self.folds != fold)
        if not calibration:
            return outer_train, np.empty(0, dtype=int), held
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed * 100 + fold)
        fit, cal = next(splitter.split(outer_train, self.y[outer_train]))
        return np.sort(outer_train[fit]), np.sort(outer_train[cal]), held


def load_inputs(data_dir, fold_path, *, features=False):
    paths = {
        "train": data_dir / "train.csv",
        "test": data_dir / "test.csv",
        "sample_submission": data_dir / "sample_submission.csv",
        "folds": fold_path,
    }
    train = pd.read_csv(paths["train"], usecols=None if features else ["id", "attrition"])
    test = pd.read_csv(paths["test"], usecols=None if features else ["id"])
    sample = pd.read_csv(paths["sample_submission"])
    splits = pd.read_csv(fold_path)
    ids, test_ids, sample_ids = (table.id.to_numpy() for table in (train, test, sample))
    positions(ids, ids, paths["train"])
    positions(test_ids, test_ids, paths["test"])
    positions(sample_ids, sample_ids, paths["sample_submission"])
    positions(test_ids, sample_ids, paths["sample_submission"])
    if pd.Index(ids).isin(test_ids).any() or list(sample) != ["id", "attrition"]:
        raise ValueError("Invalid train/test identity or sample submission schema")
    if set(train.attrition) != {"Yes", "No"}:
        raise ValueError("Expected binary Yes/No labels")
    y = train.pop("attrition").eq("Yes").to_numpy(dtype=np.int8)
    folds = splits.fold.to_numpy()[positions(splits.id, ids, fold_path)]
    if set(folds) != set(FOLDS):
        raise ValueError("Saved fold numbers must cover 0 through 4")
    if features:
        train = train.drop(columns="id")
        test = test.drop(columns="id")
        if set(train) != set(test) or len(train.columns) != 27:
            raise ValueError("Unexpected competition feature schema")
        train = train[test.columns]
    return Inputs(ids, y, folds.astype(np.int8), test_ids, sample_ids,
                  {key: file_hash(path) for key, path in paths.items()},
                  train if features else None, test if features else None)


def read_predictions(path, ids, *, y=None, folds=None, key="attrition"):
    if path.suffix == ".csv":
        frame = pd.read_csv(path, float_precision="round_trip")
        data = {name: frame[name].to_numpy() for name in frame}
    else:
        with np.load(path, allow_pickle=False) as archive:
            fields = ["id", key]
            fields += ["y", "fold"] if y is not None else []
            data = {name: archive[name] for name in fields}
    order = positions(data["id"], ids, path)
    if y is not None:
        np.testing.assert_array_equal(data["y"][order], y, err_msg=str(path))
    if folds is not None:
        np.testing.assert_array_equal(data["fold"][order], folds, err_msg=str(path))
    probability = key == "attrition"
    return checked(data[key][order], len(ids), path, probability=probability)


def paired_metrics(y, folds, scores, reference):
    auc = float(roc_auc_score(y, scores))
    before = float(roc_auc_score(y, reference))
    rows = []
    for fold in FOLDS:
        hold = folds == fold
        now = float(roc_auc_score(y[hold], scores[hold]))
        old = float(roc_auc_score(y[hold], reference[hold]))
        rows.append(dict(fold=fold, rows=int(hold.sum()), auc=now, reference_auc=old, delta=now - old))
    wins = sum(row["delta"] > 0 for row in rows)
    return dict(oof_auc=auc, reference_auc=before, delta=auc - before, folds=rows,
                folds_better=wins, passes=auc > before and wins >= 4)


def atomic_write(path, write, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            # DriveFS may expose local fsync semantics only. Publishing uses an atomic rename.
            import os
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda stream: json.dump(data, stream, indent=2, allow_nan=False), mode="w")


def write_npz(path, **arrays):
    atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


def write_run(output, inputs, oof, test, metrics, *, oof_extra=None, test_extra=None):
    output.mkdir(parents=True, exist_ok=True)
    checked(oof, len(inputs.ids), "OOF")
    write_npz(output / "oof.npz", id=inputs.ids, y=inputs.y, fold=inputs.folds,
              attrition=oof, **(oof_extra or {}))
    files = ["oof.npz"]
    if test is not None:
        checked(test, len(inputs.sample_ids), "test")
        write_npz(output / "test.npz", id=inputs.sample_ids, attrition=test, **(test_extra or {}))
        frame = pd.DataFrame({"id": inputs.sample_ids, "attrition": test})
        atomic_write(output / "submission.csv", lambda stream: frame.to_csv(stream, index=False), mode="w")
        verified = pd.read_csv(output / "submission.csv", float_precision="round_trip")
        np.testing.assert_array_equal(verified.id, inputs.sample_ids)
        np.testing.assert_array_equal(verified.attrition, test)
        files += ["test.npz", "submission.csv"]
    write_json(output / "metrics.json", dict(
        metrics, input_sha256=inputs.hashes, train_rows=len(inputs.ids), test_rows=len(inputs.sample_ids),
        output_sha256={name: file_hash(output / name) for name in files},
    ))


def reference_paths(seed):
    base = RUNS / f"gentf_bag_seed{seed}"
    return base / "alternative/oof.npz", RUNS / f"gentf_fixed_order/seed{seed}/oof.npz"
