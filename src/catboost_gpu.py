"""Run, export and verify the S6E12 Colab CatBoost folds."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiment import (
    FOLDS, ROOT, RUNS, atomic_write, checked, file_hash, id_hash, load_inputs, package_versions,
    positions, read_predictions, write_json, write_npz,
)
from tabular_members import CAT_ROUNDS, cat_frame


SEED = 42
MODEL = "catboost_large"
FOLD0_ROUNDS = 5000
PROBE_ROUNDS = 300
FILES = {"metrics.json", "oof.npz", "test.npz"}
CPU_ROOT = RUNS / "catboost_large_seed42_folds"


def export_name(fold, kind):
    return f"catboost_large_gpu_seed{SEED}_{kind}_fold{fold}.zip"


def training_parameters(args):
    return dict(depth=7, learning_rate=0.03, random_seed=42, loss_function="Logloss",
                task_type="GPU", devices="0", boosting_type="Plain", use_best_model=False,
                thread_count=4, border_count=args.border_count, max_ctr_complexity=args.max_ctr_complexity,
                gpu_cat_features_storage="CpuPinnedMemory")


def hardware():
    from catboost.utils import get_gpu_device_count

    if get_gpu_device_count() < 1:
        raise RuntimeError("CatBoost bir NVIDIA GPU bulamadı. Colab çalışma zamanı türünü GPU olarak seç.")
    details = subprocess.check_output([
        "nvidia-smi", "--id=0", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader",
    ], text=True).strip()
    print(f"NVIDIA GPU: {details}", flush=True)
    return details


@contextmanager
def locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def fit_tree(pool, folder, parameters, rounds, fingerprint, *, keep_model=False):
    from catboost import CatBoostClassifier

    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "fingerprint.json"
    expected = dict(fingerprint, iterations=rounds)
    snapshot = folder / "training.cbsnapshot"
    saved = folder / "model.cbm"
    if not manifest.is_file() and (snapshot.exists() or saved.exists()):
        raise ValueError(f"{folder}: checkpoint kimliği eksik")
    if manifest.is_file() and json.loads(manifest.read_text()) != expected:
        raise ValueError(f"{folder}: checkpoint ayarları, paketler veya GPU farklı")
    write_json(manifest, expected)
    model = CatBoostClassifier(**parameters, iterations=rounds, allow_writing_files=True,
                               train_dir=str(folder.resolve()), verbose=100 if rounds <= PROBE_ROUNDS else 500)
    if saved.is_file():
        model.load_model(str(saved))
    else:
        model.fit(pool, save_snapshot=True, snapshot_file=str(snapshot.resolve()),
                  snapshot_interval=60)
        if keep_model:
            temporary = folder / ".model.cbm.tmp"
            model.save_model(str(temporary), format="cbm")
            temporary.replace(saved)
    if model.tree_count_ != rounds:
        raise ValueError(f"{folder}: beklenen ağaç sayısı {rounds}")
    return model


def scores_from(folder, inputs, fold, *, gpu, kind="fold"):
    record = json.loads((folder / "metrics.json").read_text())
    fit, _, hold = inputs.split(SEED, fold)
    expected_device = "cuda" if gpu else "cpu"
    if (
        (record["model"], record["fold_seed"], record["fold"], record["kind"], record["device"])
        != (MODEL, SEED, fold, kind, expected_device)
        or record["input_sha256"] != inputs.hashes
        or record["base_fit_id_sha256"] != id_hash(inputs.ids[fit])
        or record["labeled_fit_y_sha256"] != id_hash(inputs.y[fit])
        or set(record["files_sha256"]) != FILES - {"metrics.json"}
        or any(file_hash(folder / name) != digest for name, digest in record["files_sha256"].items())
    ):
        raise ValueError(f"{folder}: kat, veri veya dosya hash'i eşleşmedi")
    if gpu:
        settings = record["settings"]
        rounds = settings["rounds"]
        if kind == "fold":
            inner = settings["inner_auc"]
            if set(inner) != set(map(str, CAT_ROUNDS)) or any(
                len(values) != 5 or not np.isfinite(values).all() for values in inner.values()
            ) or rounds != max(CAT_ROUNDS, key=lambda value: np.mean(inner[str(value)])):
                raise ValueError(f"{folder}: tur seçimi iç kat kayıtlarıyla uyuşmuyor")
        elif fold != 0 or rounds != FOLD0_ROUNDS:
            raise ValueError(f"{folder}: eşli ölçüm yalnızca kat 0 ve {FOLD0_ROUNDS} tur için geçerli")
        if settings["parameters"]["task_type"] != "GPU":
            raise ValueError(f"{folder}: GPU ayarları eksik")
    oof = read_predictions(folder / "oof.npz", inputs.ids[hold], y=inputs.y[hold], folds=inputs.folds[hold])
    test_path = folder / "test.npz"
    test = read_predictions(test_path, inputs.sample_ids)
    with np.load(test_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["id"], inputs.sample_ids)
    if not np.isclose(roc_auc_score(inputs.y[hold], oof), record["oof_auc"], rtol=0, atol=1e-12):
        raise ValueError(f"{folder}: OOF AUC eşleşmedi")
    return record, oof, test


def run(args, inputs, accelerator):
    from catboost import Pool

    fold, kind = args.fold, args.kind
    folder = args.run_dir / (f"fold{fold}" if kind == "fold" else f"{kind}_fold{fold}")
    parameters = training_parameters(args)
    fit, _, hold = inputs.split(SEED, fold)
    identity = dict(model=MODEL, fold_seed=SEED, fold=fold, kind=kind, device="cuda", input_sha256=inputs.hashes,
                    base_fit_id_sha256=id_hash(inputs.ids[fit]), labeled_fit_y_sha256=id_hash(inputs.y[fit]),
                    code_sha256={name: file_hash(Path(__file__).with_name(name)) for name in
                                 ("catboost_gpu.py", "tabular_members.py", "experiment.py")})
    versions = package_versions("catboost", "numpy", "pandas", "scipy", "scikit-learn")
    fingerprint = dict(identity, accelerator=accelerator, versions=versions, parameters=parameters)
    if kind == "probe":
        token = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:12]
        folder = folder.with_name(f"{folder.name}_{token}")
    with locked(folder):
        if kind == "probe" and (folder / "timing.json").is_file():
            report = json.loads((folder / "timing.json").read_text())
            if report["fingerprint"] != fingerprint:
                raise ValueError(f"{folder}: GPU veya ölçüm ayarı farklı. Yeni RUN_NAME kullan.")
            return folder, report
        if kind != "probe" and (folder / "metrics.json").is_file():
            report, _, _ = scores_from(folder, inputs, fold, gpu=True, kind=kind)
            if any(report[key] != value for key, value in identity.items()) or report["settings"]["parameters"] != parameters:
                raise ValueError(f"{folder}: tamamlanmış katın ayarları değişmiş")
            print(f"Kat {fold} doğrulandı. Eğitim tamamlanmış.", flush=True)
            return folder, report

        started = perf_counter()
        frame, cats = cat_frame(inputs.train.iloc[fit], large=True)
        labels = inputs.y[fit]
        split = StratifiedKFold(5, shuffle=True, random_state=SEED * 100 + fold)
        inner_splits = split.split(frame, labels)
        if kind == "probe":
            train, _ = next(inner_splits)
            fit_tree(Pool(frame.iloc[train], labels[train], cat_features=cats), folder, parameters,
                     PROBE_ROUNDS, fingerprint, keep_model=True)
            import pandas as pd

            history = pd.read_csv(folder / "time_left.tsv", sep="\t")
            if len(history) < PROBE_ROUNDS:
                raise ValueError("GPU zamanlama kaydı eksik")
            values = history["Passed"].to_numpy(dtype=float)
            seconds_per_tree = (values[-1] - values[49]) / (len(values) - 50) / 1000
            if not np.isfinite(seconds_per_tree) or seconds_per_tree <= 0:
                raise ValueError("GPU zamanlama kaydı geçersiz")
            report = dict(fingerprint=fingerprint, iterations=PROBE_ROUNDS, elapsed_seconds=perf_counter() - started,
                          seconds_per_tree=seconds_per_tree,
                          estimated_inner_minutes=seconds_per_tree * CAT_ROUNDS[-1] / 60,
                          estimated_fold_minutes=[seconds_per_tree * (5 * CAT_ROUNDS[-1] + rounds) / 60
                                                  for rounds in (CAT_ROUNDS[0], CAT_ROUNDS[-1])])
            write_json(folder / "timing.json", report)
            return folder, report

        inner_auc = None
        rounds = FOLD0_ROUNDS
        if kind == "fold":
            curves = {str(value): [] for value in CAT_ROUNDS}
            for inner, (train, validate) in enumerate(inner_splits):
                inner_dir = folder / f"inner{inner}"
                record_path = inner_dir / "auc.json"
                split_fingerprint = dict(identity, parameters=parameters, inner=inner,
                                         fit_sha256=id_hash(inputs.ids[fit[train]]),
                                         val_sha256=id_hash(inputs.ids[fit[validate]]))
                if record_path.is_file():
                    result = json.loads(record_path.read_text())
                    if result["fingerprint"] != split_fingerprint:
                        raise ValueError(f"{inner_dir}: tamamlanmış iç kat farklı ayarlarla çalıştırılmış")
                    aucs = result["auc"]
                else:
                    pool = Pool(frame.iloc[train], labels[train], cat_features=cats)
                    model = fit_tree(pool, inner_dir, parameters, CAT_ROUNDS[-1],
                                     dict(fingerprint, inner_split=split_fingerprint))
                    held = Pool(frame.iloc[validate], cat_features=cats)
                    aucs = {str(value): float(roc_auc_score(labels[validate],
                            model.predict_proba(held, ntree_end=value)[:, 1])) for value in CAT_ROUNDS}
                    write_json(record_path, dict(fingerprint=split_fingerprint, auc=aucs,
                                                 accelerator=accelerator, versions=versions))
                for value, curve in curves.items():
                    curve.append(aucs[value])
                print(f"Dış kat {fold}, iç kat {inner}: {aucs}", flush=True)
            inner_auc = curves
            rounds = max(CAT_ROUNDS, key=lambda value: np.mean(curves[str(value)]))

        model = fit_tree(Pool(frame, labels, cat_features=cats), folder / "outer_fit", parameters,
                         rounds, fingerprint, keep_model=True)
        test_order = positions(inputs.test_ids, inputs.sample_ids, "test")
        valid_x, _ = cat_frame(inputs.train.iloc[hold], large=True)
        test_x, _ = cat_frame(inputs.test.iloc[test_order], large=True)
        oof = checked(model.predict_proba(Pool(valid_x, cat_features=cats))[:, 1], len(hold), "OOF")
        test = checked(model.predict_proba(Pool(test_x, cat_features=cats))[:, 1], len(test_order), "test")
        write_npz(folder / "oof.npz", id=inputs.ids[hold], y=inputs.y[hold], fold=inputs.folds[hold], attrition=oof)
        write_npz(folder / "test.npz", id=inputs.sample_ids, attrition=test)
        settings = dict(rounds=rounds, parameters=parameters, inner_auc=inner_auc, categorical_features=cats,
                        effective_parameters=model.get_all_params())
        report = dict(identity, versions=versions, accelerator=accelerator, settings=settings,
                      fit_rows=len(fit), test_rows=len(test_order), oof_auc=float(roc_auc_score(inputs.y[hold], oof)),
                      seconds=perf_counter() - started,
                      files_sha256={name: file_hash(folder / name) for name in sorted(FILES - {"metrics.json"})})
        write_json(folder / "metrics.json", report)
        return folder, report


def publish_zip(destination, paths):
    hashes = {name: file_hash(path) for name, path in paths.items()}
    if destination.is_file():
        def matches(archive, name, expected):
            with archive.open(name) as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == expected

        try:
            with ZipFile(destination) as archive:
                if sorted(archive.namelist()) == sorted(hashes) and all(
                    matches(archive, name, digest) for name, digest in hashes.items()
                ):
                    return destination
        except BadZipFile:
            pass

    def save(stream):
        with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
            for name, path in paths.items():
                archive.write(path, name)

    atomic_write(destination, save)
    return destination


def transfer_archives(paths):
    allowed = {export_name(fold, "fold") for fold in range(1, 5)} | {export_name(0, "matched")}
    for path in paths:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if sorted(names) == sorted(FILES):
                yield archive
                continue
            if not names or len(names) != len(set(names)) or set(names) - allowed:
                raise ValueError(f"{path}: beklenmeyen ZIP içeriği")
            for name in sorted(names):
                with archive.open(name) as source, TemporaryFile() as temporary:
                    shutil.copyfileobj(source, temporary)
                    temporary.seek(0)
                    with ZipFile(temporary) as inner:
                        yield inner


def import_colab(archives, destination, inputs, cpu_root):
    def recipe(metrics):
        return metrics["settings"]["parameters"], metrics["code_sha256"], metrics["versions"]

    with locked(destination):
        existing = [recipe(json.loads(path.read_text())) for path in destination.glob("*/metrics.json")]
        common = existing[0] if existing else None
        if any(value != common for value in existing):
            raise ValueError(f"{destination}: farklı GPU eğitim tarifleri aynı dizinde")
        for archive in transfer_archives(archives):
            if sorted(archive.namelist()) != sorted(FILES):
                raise ValueError("Her kat ZIP’i yalnızca metrics.json, oof.npz ve test.npz içermeli")
            with TemporaryDirectory(dir=destination) as temporary:
                staging = Path(temporary) / "checked"
                staging.mkdir()
                for name in FILES:
                    with archive.open(name) as source, (staging / name).open("wb") as output:
                        shutil.copyfileobj(source, output)
                metrics = json.loads((staging / "metrics.json").read_text())
                fold, kind = metrics["fold"], metrics["kind"]
                if type(fold) is not int or (fold, kind) not in ([(0, "matched")] + [(i, "fold") for i in range(1, 5)]):
                    raise ValueError("Geçersiz dış kat veya koşu türü")
                scores_from(staging, inputs, fold, gpu=True, kind=kind)
                if common is not None and recipe(metrics) != common:
                    raise ValueError("GPU tarifi veya paket sürümleri farklı. Ayrı çıktı dizinine aktar.")
                common = recipe(metrics)
                target = destination / (f"fold{fold}" if kind == "fold" else "matched_fold0")
                if target.exists():
                    if any(file_hash(staging / name) != file_hash(target / name) for name in FILES):
                        raise FileExistsError(f"{target}: farklı bir kat sonucu zaten var")
                else:
                    staging.rename(target)
                print(f"İçe aktarıldı: {target}", flush=True)
        cpu = cpu_root / "fold0"
        gpu = destination / "matched_fold0"
        if (cpu / "metrics.json").is_file() and (gpu / "metrics.json").is_file():
            left, cpu_oof, cpu_test = scores_from(cpu, inputs, 0, gpu=False)
            right, gpu_oof, gpu_test = scores_from(gpu, inputs, 0, gpu=True, kind="matched")
            if left["settings"]["rounds"] != right["settings"]["rounds"]:
                raise ValueError("CPU ve GPU kat 0 tur sayıları farklı")
            from scipy.stats import spearmanr

            comparison = dict(fold=0, rounds=right["settings"]["rounds"], cpu_auc=left["oof_auc"],
                              gpu_auc=right["oof_auc"], delta=right["oof_auc"] - left["oof_auc"],
                              oof_spearman=float(spearmanr(cpu_oof, gpu_oof).statistic),
                              test_spearman=float(spearmanr(cpu_test, gpu_test).statistic),
                              cpu_metrics_sha256=file_hash(cpu / "metrics.json"),
                              gpu_metrics_sha256=file_hash(gpu / "metrics.json"))
            write_json(destination / "cpu_gpu_fold0.json", comparison)
            print(json.dumps(comparison, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path, default=ROOT / "artifacts/folds/stratified5_seed42.csv")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--fold", required=True, type=int, choices=FOLDS)
    train.add_argument("--kind", choices=("probe", "matched", "fold"), required=True)
    train.add_argument("--run-dir", required=True, type=Path)
    train.add_argument("--export-dir", required=True, type=Path)
    train.add_argument("--max-ctr-complexity", type=int, default=4, choices=range(1, 5))
    train.add_argument("--border-count", type=int, default=254, choices=(128, 254))
    imports = commands.add_parser("import-colab")
    imports.add_argument("archives", type=Path, nargs="+")
    imports.add_argument("--output-dir", type=Path, default=RUNS / "catboost_large_gpu_seed42_folds")
    imports.add_argument("--cpu-fold-runs", type=Path, default=CPU_ROOT)
    args = parser.parse_args()
    if args.command == "import-colab":
        import_colab(args.archives, args.output_dir, load_inputs(args.data_dir, args.folds), args.cpu_fold_runs)
        return
    if (args.kind == "matched") != (args.fold == 0):
        parser.error("Use fold 0 for matched only and folds 1–4 for probe or fold")
    accelerator = hardware()
    inputs = load_inputs(args.data_dir, args.folds, features=True)
    folder, report = run(args, inputs, accelerator)
    if args.kind == "probe":
        print(json.dumps({key: value for key, value in report.items() if key != "fingerprint"}, indent=2), flush=True)
    else:
        path = publish_zip(args.export_dir / export_name(args.fold, args.kind), {name: folder / name for name in sorted(FILES)})
        print(f"AUC {report['oof_auc']:.9f}. ZIP: {path}", flush=True)


if __name__ == "__main__":
    main()
