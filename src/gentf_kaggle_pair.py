"""Build a private Kaggle notebook that runs two existing GenTF jobs independently."""

import json
import re
from pathlib import Path


SINGLE_NOTEBOOK = "gentf_full_fold.ipynb"
PAIR_NOTEBOOK = "gentf_pair.ipynb"
OUTPUT_LINE = 'output = Path("/kaggle/working")'
PAIR_ARCHIVE = "gentf_pair.zip"
OWNER = "bulsahkecici"
COMPETITION = "playground-series-s6e12"


RUNTIME = '''import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


THREAD_COUNT = "2"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
WORKER_COMMAND = (
    "import runpy, sys, torch; "
    "torch.set_num_threads(2); torch.set_num_interop_threads(2); "
    "runpy.run_path(sys.argv[1], run_name='__main__')"
)
REQUIRED = ("gentf_full_metrics.json", "gentf_full_val.csv")
OPTIONAL = "gentf_full_test.csv"
PRINT_LOCK = threading.Lock()


def gpu_ids():
    import torch

    count = torch.cuda.device_count()
    if count != 2:
        raise RuntimeError(f"Two visible CUDA GPUs are required. Found {count}. Select Kaggle GPU T4 x2.")
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    if configured is None:
        return ("0", "1")
    ids = tuple(device.strip() for device in configured.split(","))
    if len(ids) != 2 or len(set(ids)) != 2 or not all(ids):
        raise RuntimeError(f"Cannot isolate two CUDA devices from CUDA_VISIBLE_DEVICES={configured!r}.")
    return ids


def log(slug, message):
    with PRINT_LOCK:
        print(f"[{slug}] {message}", flush=True)


def drain_output(slug, stream):
    with stream:
        for line in stream:
            log(slug, line.rstrip("\\r\\n"))


def start_worker(slug, device, source, stage, working):
    output = stage / slug
    output.mkdir()
    script = stage / f"{slug}.py"
    lines = [
        f"output = Path({str(output)!r})\\n" if line.rstrip("\\r\\n") == OUTPUT_LINE else line
        for line in source.splitlines(keepends=True)
    ]
    script.write_text("".join(lines), encoding="utf-8")
    env = os.environ.copy()
    env.update({name: THREAD_COUNT for name in THREAD_ENV})
    env.update(CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1")
    log(slug, f"Starting on CUDA device {device} with {THREAD_COUNT} CPU math threads")
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", WORKER_COMMAND, str(script)],
        cwd=working, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    reader = threading.Thread(target=drain_output, args=(slug, process.stdout), daemon=True)
    reader.start()
    return process, reader


def wait_workers(workers):
    while True:
        statuses = {slug: process.poll() for slug, (process, _) in workers.items()}
        failures = [f"{slug} (exit {code})" for slug, code in statuses.items() if code not in (0, None)]
        if failures:
            raise RuntimeError(f"GenTF worker failed: {', '.join(failures)}. See its prefixed output.")
        if all(code == 0 for code in statuses.values()):
            return
        time.sleep(0.5)


def stop_workers(workers):
    for process, _ in workers.values():
        if process.poll() is None:
            process.terminate()
    for process, reader in workers.values():
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=10)


def create_archive(stage, sources, working):
    temporary = stage / PAIR_ARCHIVE
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for slug in sources:
            folder = stage / slug
            for filename in REQUIRED:
                path = folder / filename
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Worker {slug} did not produce {filename}.")
                archive.write(path, arcname=f"{slug}/{filename}")
            if (folder / OPTIONAL).is_file():
                archive.write(folder / OPTIONAL, arcname=f"{slug}/{OPTIONAL}")
    os.replace(temporary, working / PAIR_ARCHIVE)


def run_pair(sources, working=Path("/kaggle/working")):
    devices = gpu_ids()
    with TemporaryDirectory(prefix=".gentf-pair-", dir=working) as directory:
        stage = Path(directory)
        workers = {}
        try:
            for (slug, source), device in zip(sources.items(), devices):
                workers[slug] = start_worker(slug, device, source, stage, working)
            wait_workers(workers)
        finally:
            stop_workers(workers)
        create_archive(stage, sources, working)
    print(f"Both GenTF workers completed. Archive: {working / PAIR_ARCHIVE}", flush=True)
'''


def read_worker(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    if code.splitlines().count(OUTPUT_LINE) != 1:
        raise ValueError(f"Expected exactly one working-directory assignment in {path}")
    compile(code, str(path), "exec")
    return code


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def make_pair_bundle(work, first_slug, second_slug, pair_slug):
    """Write the Kaggle upload directory for two independent existing single-fold jobs."""
    slugs = (first_slug, second_slug, pair_slug)
    if len(set(slugs)) != 3 or not all(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) for slug in slugs):
        raise ValueError("The two worker slugs and the pair slug must be distinct canonical Kaggle slugs")
    title = pair_slug.replace("-", " ")
    if len(title) < 5:
        raise ValueError("The Kaggle notebook title must have at least five characters")
    work = Path(work)
    sources = {slug: read_worker(work / slug / SINGLE_NOTEBOOK) for slug in slugs[:2]}
    config = f"OUTPUT_LINE = {OUTPUT_LINE!r}\nPAIR_ARCHIVE = {PAIR_ARCHIVE!r}\nWORKERS = {sources!r}\n"
    code = config + "\n" + RUNTIME + "\nrun_pair(WORKERS)\n"
    compile(code, PAIR_NOTEBOOK, "exec")
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": [f"# {title}\n", "\n",
                "Run two independent GenTF folds, one per GPU, and export their outputs in one archive.\n"]},
            {"cell_type": "code", "metadata": {}, "source": code.splitlines(keepends=True),
                "execution_count": None, "outputs": []},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    target = work / pair_slug
    target.mkdir(exist_ok=True)
    write_json(target / PAIR_NOTEBOOK, notebook)
    write_json(target / "kernel-metadata.json", {
        "id": f"{OWNER}/{pair_slug}", "title": title, "code_file": PAIR_NOTEBOOK, "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4", "competition_sources": [COMPETITION],
        "dataset_sources": [], "kernel_sources": [], "model_sources": [],
    })
    return target
