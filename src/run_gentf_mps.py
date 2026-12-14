"""Run a configured GenTF notebook on Apple MPS with epoch checkpoints."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from textwrap import indent
import time


ROOT = Path(__file__).resolve().parents[1]
POWER_PAUSED = 75
CHECKPOINT = ".gentf-checkpoint.pt"
METRICS = "gentf_full_metrics.json"
VALIDATION = "gentf_full_val.csv"
TEST = "gentf_full_test.csv"


class PowerPaused(Exception):
    pass


class PowerGate:
    def __init__(self):
        self.next_check = 0.0

    def __call__(self, force=False):
        now = time.monotonic()
        if not force and now < self.next_check:
            return
        power = subprocess.run(
            ["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, check=True, timeout=5,
        )
        if not power.stdout.startswith("Now drawing from 'AC Power'"):
            raise PowerPaused("AC power is required. Resume with the same bundle and output directory.")
        self.next_check = now + 20


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected GenTF notebook structure near {old.splitlines()[0]!r}.")
    return source.replace(old, new, 1)


def compile_bundle(bundle):
    notebook = json.loads(bundle.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if len(code) != 5:
        raise ValueError("Expected the five canonical GenTF code cells.")
    config, data, model, train, export = code
    settings = {}
    for statement in ast.parse(config).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id in {"FOLD", "FOLD_SEED", "MODEL_SEED", "EPOCHS", "SCORE_TEST"}:
                settings[target.id] = ast.literal_eval(statement.value)
    if set(settings) != {"FOLD", "FOLD_SEED", "MODEL_SEED", "EPOCHS", "SCORE_TEST"}:
        raise ValueError("The notebook is missing a GenTF fold or run setting.")
    if type(settings["SCORE_TEST"]) is not bool:
        raise ValueError("The GenTF SCORE_TEST setting must be a boolean.")
    config = replace_once(config, '''if not torch.cuda.is_available():
    raise RuntimeError("A GPU is required for the full fold.")
DEVICE = torch.device("cuda")
print("Accelerator", torch.cuda.get_device_name(), flush=True)''', '''DEVICE = torch.device(_device)
torch.set_num_threads(_threads)
print("Accelerator", _accelerator, flush=True)''')
    data = replace_once(data, '''    for root in (
        Path("/kaggle/input/competitions") / COMPETITION,
        Path("/kaggle/input") / COMPETITION,
        Path("data"),
    ):''', '    for root in (_data_dir,):')
    train = replace_once(train, 'torch.amp.GradScaler("cuda")', 'torch.amp.GradScaler(DEVICE.type)')
    if train.count('torch.autocast("cuda", dtype=torch.float16)') != 2:
        raise ValueError("Expected CUDA autocast in GenTF training and scoring.")
    train = train.replace('torch.autocast("cuda", dtype=torch.float16)', 'torch.autocast(DEVICE.type, dtype=torch.float16)')
    train = replace_once(train, '''    losses = []
    started = time.perf_counter()
    net.train()
    for epoch in range(EPOCHS):''', '''    losses, elapsed = _checkpoint.restore(net, optimizer, scheduler, scaler, EPOCHS)
    started = time.perf_counter()
    net.train()
    for epoch in range(len(losses), EPOCHS):
        _power(force=True)''')
    train = replace_once(train, '            optimizer.zero_grad(set_to_none=True)',
                         '            _power()\n            optimizer.zero_grad(set_to_none=True)')
    train = replace_once(train, '        losses.append(average_loss)', '''        losses.append(average_loss)
        _checkpoint.save(net, optimizer, scheduler, scaler, losses, elapsed + time.perf_counter() - started)
        _power(force=True)''')
    train = replace_once(train, '    return net, losses, time.perf_counter() - started',
                         '    return net, losses, elapsed + time.perf_counter() - started')
    train = replace_once(train, '        for iteration in range(1, orders + 1):',
                         '        for iteration in range(1, orders + 1):\n            _power()')

    export = replace_once(export, 'output = Path("/kaggle/working")', 'output = _output_dir')
    export = replace_once(export, '"gpu": torch.cuda.get_device_name()', '"gpu": _accelerator')
    validation_start = export.index('val_started = time.perf_counter()')
    test_start = export.index('\nif SCORE_TEST:')
    validation = replace_once(export[validation_start:test_start], 'write_json(metrics, output / "gentf_full_metrics.json")',
                              '_record_validation(metrics)\nwrite_json(metrics, output / "gentf_full_metrics.json")')
    test = replace_once(export[test_start:], 'if SCORE_TEST:', 'if SCORE_TEST and not _test_completed(metrics):')
    test = replace_once(test, '    metrics["test_seconds"] = time.perf_counter() - test_started',
                        '    metrics["test_seconds"] = time.perf_counter() - test_started\n    _record_test(metrics)')
    export = (export[:validation_start] + 'metrics = _read_validation(losses)\nif metrics is None:\n'
              + indent(validation, '    ') + test)
    return settings, [compile(cell, f"{bundle}:cell {number}", "exec")
                      for number, cell in enumerate((config, data, model, train, export), start=1)]


class Checkpoint:
    def __init__(self, torch, directory, fingerprint, device="mps"):
        self.torch = torch
        self.accelerator = getattr(torch, device)
        self.rng_key = f"{device}_rng"
        self.path = directory / CHECKPOINT
        self.fingerprint = fingerprint

    def restore(self, model, optimizer, scheduler, scaler, epochs):
        if not self.path.is_file():
            return [], 0.0
        torch = self.torch
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["fingerprint"] != self.fingerprint:
            raise ValueError("Checkpoint inputs or Torch version differ from this run.")
        losses = state["losses"]
        if not 1 <= len(losses) <= epochs:
            raise ValueError("Invalid checkpoint epoch count.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        self.accelerator.set_rng_state(state[self.rng_key])
        print(f"Restored completed epoch {len(losses)}/{epochs}", flush=True)
        return losses, state["elapsed"]

    def save(self, model, optimizer, scheduler, scaler, losses, elapsed):
        torch = self.torch
        self.accelerator.synchronize()
        payload = {
            "fingerprint": self.fingerprint, "losses": losses, "elapsed": elapsed,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "cpu_rng": torch.get_rng_state(), self.rng_key: self.accelerator.get_rng_state(),
        }
        temporary = self.path.with_suffix(".tmp")
        try:
            with temporary.open("wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


class Outputs:
    def __init__(self, directory, fingerprint, settings, device="mps"):
        self.directory = directory
        self.fingerprint = fingerprint
        self.settings = settings
        self.fingerprint_key = f"{device}_run_fingerprint"
        self.validation_key = f"{device}_validation_sha256"
        self.test_key = f"{device}_test_sha256"

    def path(self, name):
        return self.directory / name

    def record_validation(self, metrics):
        metrics[self.fingerprint_key] = self.fingerprint
        metrics[self.validation_key] = sha256(self.path(VALIDATION))

    def record_test(self, metrics):
        metrics[self.test_key] = sha256(self.path(TEST))

    def read_validation(self, losses):
        if not self.path(METRICS).is_file():
            return None
        metrics = json.loads(self.path(METRICS).read_text(encoding="utf-8"))
        if metrics.get(self.fingerprint_key) != self.fingerprint:
            raise ValueError("Existing metrics belong to a different GenTF run.")
        if (metrics["train_loss_by_epoch"] == losses and self.path(VALIDATION).is_file()
                and metrics.get(self.validation_key) == sha256(self.path(VALIDATION))):
            print("Reusing completed validation output", flush=True)
            return metrics
        return None

    def test_completed(self, metrics):
        return (metrics.get("test_seconds", 0) > 0 and self.path(TEST).is_file()
                and metrics.get(self.test_key) == sha256(self.path(TEST)))

    def finish(self, metrics):
        expected = (self.settings["FOLD_SEED"], self.settings["MODEL_SEED"], self.settings["FOLD"])
        if (metrics["fold_seed"], metrics["model_seed"], metrics["fold"]) != expected:
            raise ValueError("Unexpected fold metadata in the local outputs.")
        if len(metrics["train_loss_by_epoch"]) != self.settings["EPOCHS"]:
            raise ValueError("The fixed training schedule is incomplete.")
        if metrics[self.validation_key] != sha256(self.path(VALIDATION)):
            raise ValueError("The stored validation output is incomplete.")
        files = [METRICS, VALIDATION]
        if self.settings["SCORE_TEST"]:
            if not self.test_completed(metrics):
                raise ValueError("The stored test output is incomplete.")
            files.append(TEST)
        payload = {"fingerprint": self.fingerprint, "sha256": {name: sha256(self.path(name)) for name in files}}
        temporary = self.path(".finished.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path("finished"))


def no_power_gate(force=False):
    pass


def run(bundle, data_dir, output, threads, power=no_power_gate, *, device="mps", data_hashes=None):
    power(force=True)
    settings, compiled = compile_bundle(bundle)
    import torch

    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is required for the GenTF fallback.")
        accelerator = "Apple MPS"
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required. Select a GPU runtime before starting GenTF.")
        accelerator = torch.cuda.get_device_name()
    else:
        raise ValueError(f"Unsupported GenTF device {device!r}.")
    fingerprint = {
        "format": 1, "notebook_sha256": sha256(bundle), "torch": str(torch.__version__),
        "train_sha256": sha256(data_dir / "train.csv"), "test_sha256": sha256(data_dir / "test.csv"),
    }
    if data_hashes is not None:
        for key, expected in data_hashes.items():
            if fingerprint[key] != expected:
                raise ValueError(f"Competition input SHA-256 mismatch for {key}.")
    if device == "cuda":
        fingerprint["device"] = device
    output.mkdir(parents=True, exist_ok=True)
    with (output / f".gentf-{device}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outputs = Outputs(output, fingerprint, settings, device)
        checkpoint = Checkpoint(torch, output, fingerprint, device)
        if outputs.path("finished").is_file():
            finished = json.loads(outputs.path("finished").read_text(encoding="utf-8"))
            required = {METRICS, VALIDATION} | ({TEST} if settings["SCORE_TEST"] else set())
            if finished["fingerprint"] != fingerprint or set(finished["sha256"]) != required:
                raise ValueError("The completed GenTF run does not match the requested input.")
            if any(sha256(outputs.path(name)) != value for name, value in finished["sha256"].items()):
                raise ValueError("A completed GenTF export changed after verification.")
            checkpoint.path.unlink(missing_ok=True)
            return
        namespace = {
            "_data_dir": data_dir, "_output_dir": output, "_threads": threads, "_power": power,
            "_device": device, "_accelerator": accelerator,
            "_checkpoint": checkpoint, "_read_validation": outputs.read_validation,
            "_record_validation": outputs.record_validation, "_record_test": outputs.record_test,
            "_test_completed": outputs.test_completed,
        }
        for cell in compiled:
            power(force=True)
            exec(cell, namespace)
        outputs.finish(namespace["metrics"])
        checkpoint.path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        run(args.bundle.resolve(), args.data_dir.resolve(), args.output_dir.resolve(), args.threads, PowerGate())
    except PowerPaused as error:
        print(error, flush=True)
        return POWER_PAUSED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
