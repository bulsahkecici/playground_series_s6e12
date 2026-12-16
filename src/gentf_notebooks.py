"""Generate private Colab and Kaggle jobs from the same GenTF Python entry point."""

import argparse
import base64
import io
import json
from pathlib import Path
from textwrap import indent
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiment import FOLDS, ROOT, SEEDS, atomic_write, file_hash, write_json


SOURCE_FILES = ("experiment.py", "gentf.py", "gentf_field_llr.py")
DATA_FILES = ("train.csv", "test.csv", "sample_submission.csv")


def payload():
    data = io.BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for name in SOURCE_FILES:
            archive.writestr(ZipInfo(f"src/{name}"), (ROOT / "src" / name).read_bytes(), compress_type=ZIP_DEFLATED)
    return base64.b64encode(data.getvalue()).decode()


def write_input_package(path):
    def pack(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name in DATA_FILES:
                archive.write(ROOT / "data" / name, f"data/{name}")
            for seed in SEEDS:
                name = f"stratified5_seed{seed}.csv"
                archive.write(ROOT / "artifacts/folds" / name, f"folds/{name}")

    atomic_write(path, pack)


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.splitlines(keepends=True))


def notebook(provider, source, hashes, fold_hashes):
    colab = provider == "colab"
    markdown = (
        "# S6E12 GenTF eşli pilot\n"
        "İlk çalıştırmada iki kolun birer epoch süresini ölç ve kalan kotayı kontrol et. "
        "Sonraki çalıştırmada aynı çıktı yoluyla 20 epoch’a devam et.\n"
    )
    setup = """import base64
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA runtime required")
print("Accelerator:", torch.cuda.get_device_name())
"""
    config = """SEED = 42
FOLD = 0
MODEL_SEED = 21
KIND = "fold"  # fold, calibration, full
VARIANTS = ("control", "masked")
STOP_AFTER_EPOCH = 1
""" if colab else """SEED = 42
FOLD = 2
MODEL_SEED = 21
KIND = "fold"
VARIANTS = ("control", "masked")
STOP_AFTER_EPOCH = 1
# After each successful commit, mount its private output here for the next commit.
RESUME_FROM = None
"""
    storage = """from google.colab import drive
drive.mount("/content/drive")
persistent = Path("/content/drive/MyDrive/S6E12 GenTF Colab/Semi-supervised")
work = Path("/content/s6e12-gentf")
archive_path = persistent / "s6e12-gentf-pilot-inputs.zip"
with ZipFile(archive_path) as archive:
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        archive.extract(f"data/{name}", work)
    archive.extract(f"folds/stratified5_seed{SEED}.csv", work)
data_dir = work / "data"
fold_dir = work / "folds"
out = persistent / "runs"
""" if colab else """work = Path("/kaggle/working/s6e12-code")
out = Path("/kaggle/working/runs")
fold_dir = Path("/kaggle/input/datasets/bulsahkecici/s6e12-saved-folds")
if not fold_dir.is_dir():
    fold_dir = Path("/kaggle/input/s6e12-saved-folds")
data_dir = Path("/kaggle/input/competitions/playground-series-s6e12")
if not data_dir.is_dir():
    data_dir = Path("/kaggle/input/playground-series-s6e12")
if RESUME_FROM is not None:
    checkpoint_source = Path(RESUME_FROM)
    if not checkpoint_source.is_dir():
        raise FileNotFoundError(checkpoint_source)
    shutil.copytree(checkpoint_source, out, dirs_exist_ok=True)
"""
    verify = """
work.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(base64.b64decode(PACKAGE))) as archive:
    archive.extractall(work)

for name, expected in DATA_HASHES.items():
    path = data_dir / name
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected competition input {name}")
fold_path = fold_dir / f"stratified5_seed{SEED}.csv"
with fold_path.open("rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != FOLD_HASHES[SEED]:
    raise ValueError("Saved folds differ from the original split")
out.mkdir(parents=True, exist_ok=True)
probe = out / ".write-probe"
probe.write_text("checkpoint storage")
probe.unlink()
"""
    runner = """fold_name = f"fold{FOLD}" if KIND != "full" else "full"
fold_args = ["--fold", str(FOLD)] if KIND != "full" else []
for variant in VARIANTS:
    if variant not in ("control", "masked", "supervised"):
        raise ValueError(variant)
    dest = out / f"seed{SEED}_{variant}_model{MODEL_SEED}" / fold_name
    command = [
        sys.executable, "-u", str(work / "src/gentf.py"), "--device", "cuda",
        "--kind", KIND, "--seed", str(SEED), "--model-seed", str(MODEL_SEED),
        *fold_args, "--stop-after-epoch", str(STOP_AFTER_EPOCH),
        "--data-dir", str(data_dir), "--folds", str(fold_path),
        "--output-dir", str(dest),
    ]
    if variant == "masked":
        command.append("--semi")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "worker.log").open("a", buffering=1) as log:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        ) as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
"""
    cells = [dict(cell_type="markdown", metadata={}, source=markdown.splitlines(keepends=True)), code(config),
             code(setup + storage), code(f"PACKAGE = {source!r}\nDATA_HASHES = {hashes!r}\nFOLD_HASHES = {fold_hashes!r}\n" + verify), code(runner)]
    return dict(cells=cells, metadata=dict(
        accelerator="GPU", kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python"),
        **({"colab": {"gpuType": "L4", "provenance": []}} if colab else {}),
    ), nbformat=4, nbformat_minor=4)


def training_colab_notebook(source, hashes, fold_hashes, seed, model_seed, fold, variant):
    result = notebook("colab", source, hashes, fold_hashes)
    result["metadata"]["colab"]["gpuType"] = "T4"
    label = {"masked": "Maskeli", "supervised": "Denetimli"}[variant]
    folds = tuple(FOLDS) if fold is None else (fold,)
    scope = "Beş kat sırayla" if fold is None else f"Kat {fold}"
    result["cells"][0]["source"] = [
        f"# S6E12 · {label} GenTF · Seed {seed} · Model {model_seed} · {scope}\n",
        "Colab’da GPU çalışma zamanı seç, tüm hücreleri çalıştır ve Drive’ı bağla.\n",
        "Her epoch'ta checkpoint Drive'daki `runs/` klasörüne yazılır. "
        "Kesinti olursa aynı çalışma zamanı türüyle bu notebook’u yeniden çalıştır.\n",
        "Tamamlanmış kat doğrulanır ve eğitim atlanır. Her kat tamamlandığında `exports/` "
        "altında bir ZIP oluşur. ZIP’i açmadan yerel "
        "`artifacts/runs/colab_inbox/` klasörüne koy.\n",
    ]
    result["cells"][1] = code(
        f"SEED = {seed}\nFOLDS_TO_RUN = {folds!r}\nMODEL_SEED = {model_seed}\n"
        f'KIND = "fold"\nVARIANTS = ("{variant}",)\nSTOP_AFTER_EPOCH = 20\n'
    )
    runner = "".join(result["cells"][-1]["source"])
    result["cells"][-1] = code("def run_fold(FOLD):\n" + indent(runner, "    "))
    result["cells"].append(code("""from dataclasses import asdict
import json
from zipfile import BadZipFile, ZIP_STORED, ZipFile

sys.path.insert(0, str(work / "src"))
from experiment import atomic_write, file_hash
from gentf import Settings

variant, = VARIANTS
member = f"seed{SEED}_{variant}_model{MODEL_SEED}"
prediction_files = ("oof.npz", "test.npz")
expected_inputs = {name.removesuffix(".csv"): digest for name, digest in DATA_HASHES.items()}
expected_inputs["folds"] = FOLD_HASHES[SEED]


def completed_outputs(folder, fold):
    metrics_path = folder / "metrics.json"
    if not metrics_path.is_file():
        return None
    metrics = json.loads(metrics_path.read_text())
    if (metrics["fold_seed"], metrics["model_seed"], metrics["fold"], metrics["semi"], metrics["kind"]) != (
        SEED, MODEL_SEED, fold, variant == "masked", "fold",
    ) or metrics["input_sha256"] != expected_inputs or metrics["settings"] != asdict(Settings()):
        raise ValueError(f"Completed run differs from this notebook: {folder}")
    if metrics["epochs_completed"] != STOP_AFTER_EPOCH:
        return None
    hashes = metrics["files_sha256"]
    if any(not (folder / name).is_file() or file_hash(folder / name) != hashes[name] for name in prediction_files):
        return None
    return {"metrics.json": file_hash(metrics_path), **hashes}


def export_fold(folder, fold, hashes):
    export_path = persistent / "exports" / f"{member}_fold{fold}.zip"
    if export_path.is_file():
        try:
            with ZipFile(export_path) as archive:
                if sorted(archive.namelist()) == sorted(hashes) and all(
                    file_hash_in_archive(archive, name) == digest for name, digest in hashes.items()
                ):
                    return export_path
        except BadZipFile:
            pass

    def package_outputs(stream):
        with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
            for name in hashes:
                archive.write(folder / name, name)

    atomic_write(export_path, package_outputs)
    return export_path


def file_hash_in_archive(archive, name):
    with archive.open(name) as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


for fold in FOLDS_TO_RUN:
    folder = out / member / f"fold{fold}"
    hashes = completed_outputs(folder, fold)
    if hashes is None:
        print(f"Kat {fold}: eğitim veya checkpoint'ten devam", flush=True)
        run_fold(fold)
        hashes = completed_outputs(folder, fold)
        if hashes is None:
            raise ValueError(f"Kat {fold} için tamamlanmış tahminler bulunamadı")
    else:
        print(f"Kat {fold}: tamamlanmış çıktı doğrulandı", flush=True)
    print(f"Hazır: {export_fold(folder, fold, hashes)}", flush=True)
"""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "notebooks")
    parser.add_argument("--colab-input-package", type=Path, help="Optionally package the competition CSVs and saved folds")
    colab = parser.add_mutually_exclusive_group()
    colab.add_argument("--colab-fold", type=int, choices=FOLDS, action="append",
                       help="Generate a Colab training and export notebook for this fold")
    colab.add_argument("--colab-all-folds", action="store_true",
                       help="Run all five folds in a single sequential Colab notebook")
    parser.add_argument("--variant", choices=("masked", "supervised"), default="masked")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--model-seed", type=int, default=21)
    args = parser.parse_args()
    if args.colab_input_package:
        write_input_package(args.colab_input_package)
    hashes = {name: file_hash(ROOT / "data" / name) for name in DATA_FILES}
    fold_hashes = {seed: file_hash(ROOT / f"artifacts/folds/stratified5_seed{seed}.csv") for seed in SEEDS}
    source = payload()
    if args.colab_all_folds:
        name = f"gentf_colab_seed{args.seed}_model{args.model_seed}_all_folds.ipynb"
        jobs = {name: training_colab_notebook(source, hashes, fold_hashes, args.seed, args.model_seed, None, args.variant)}
    elif args.colab_fold:
        jobs = {
            f"gentf_colab_seed{args.seed}_model{args.model_seed}_fold{fold}.ipynb":
            training_colab_notebook(source, hashes, fold_hashes, args.seed, args.model_seed, fold, args.variant)
            for fold in args.colab_fold
        }
    else:
        jobs = {
            f"gentf_semisupervised_{provider}.ipynb": notebook(provider, source, hashes, fold_hashes)
            for provider in ("colab", "kaggle")
        }
    for name, result in jobs.items():
        for i, cell in enumerate(result["cells"]):
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), f"{name}:{i}", "exec")
        write_json(args.output_dir / name, result)


if __name__ == "__main__":
    main()
