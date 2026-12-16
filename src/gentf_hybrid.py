"""Compare paired fixed-order GenTF objectives from the same eight-epoch checkpoint."""

import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import platform

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from experiment import (
    FOLDS, ROOT, SEEDS, atomic_write, file_hash, id_hash, load_inputs, package_versions,
    positions, write_json, write_npz,
)
from fixed_order_experiment import DRIVERS
from gentf import Features, GenTF, Settings, score, train, training_plan


COMMON_EPOCHS = 8
BCE_WEIGHT = 0.25
SETTINGS = Settings(epochs=10, width=192, layers=4, heads=6, training_batch=512,
                    scoring_batch=1024, validation_orders=1, test_orders=1)


class FixedFeatures(Features):
    def __init__(self, train, test, device):
        self.field_order = tuple(name for name in train if name not in DRIVERS) + DRIVERS
        if sorted(self.field_order) != sorted(train.columns):
            raise ValueError("Fixed order must cover every feature exactly once")
        super().__init__(train, test, device)
        fields = [train.columns.get_loc(name) for name in self.field_order]
        slots = self.field_slots[fields].flatten()
        self.fixed_slots = slots[slots >= 0]

    def orders(self, count, generator=None):
        return self.fixed_slots.expand(count, -1)


class HybridObjective(GenTF):
    def __init__(self, features, settings, log_prior):
        super().__init__(features, settings, semi=False)
        self.log_prior = log_prior
        self.bce_weight = 0.0

    def forward(self, rows, conditioning, order, *, use_mask=False):
        if not self.training or self.bce_weight == 0.0:
            return super().forward(rows, conditioning, order, use_mask=use_mask)
        positive = super().forward(rows, torch.ones_like(conditioning), order).sum(dim=1)
        negative = super().forward(rows, torch.zeros_like(conditioning), order).sum(dim=1)
        true_log_likelihood = torch.where(conditioning.bool(), positive, negative)
        label_loss = F.binary_cross_entropy_with_logits(
            positive - negative + self.log_prior, conditioning.float(), reduction="none",
        )
        # The common trainer takes the negative row sum per feature token.
        return (true_log_likelihood - self.data.slots * self.bce_weight * label_loss)[:, None]


def fork_checkpoint(source, destination, shared_fingerprint, branch_fingerprint):
    if destination.exists():
        return
    state = torch.load(source, map_location="cpu", weights_only=True)
    if state["fingerprint"] != shared_fingerprint or len(state["losses"]) != COMMON_EPOCHS:
        raise ValueError("Both branches must start from the verified eight-epoch checkpoint")
    state["fingerprint"] = branch_fingerprint
    atomic_write(destination, lambda stream: torch.save(state, stream))


def run(args, settings=SETTINGS):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    inputs = load_inputs(args.data_dir, args.folds, features=True)
    fit, _, hold = inputs.split(args.seed, args.fold)
    rows, labels = training_plan(inputs, fit, False)
    features = FixedFeatures(inputs.train, inputs.test, device)
    log_prior = float(np.log(inputs.y[fit].mean() / (1 - inputs.y[fit].mean())))
    source_files = ("gentf_hybrid.py", "gentf.py", "experiment.py", "gentf_field_llr.py", "fixed_order_experiment.py")
    fingerprint = dict(
        input_sha256=inputs.hashes, fold_seed=args.seed, fold=args.fold, model_seed=args.model_seed,
        settings=asdict(settings), field_order=list(features.field_order), common_epochs=COMMON_EPOCHS,
        bce_weight=BCE_WEIGHT, log_prior=log_prior, fit_id_sha256=id_hash(inputs.ids[fit]),
        fit_label_sha256=id_hash(inputs.y[fit]), device=str(device), threads=args.threads,
        accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        versions=package_versions("torch", "numpy", "pandas", "scikit-learn", "scipy"),
        code_sha256={name: file_hash(Path(__file__).with_name(name)) for name in source_files},
    )
    torch.manual_seed(args.model_seed * 100 + args.fold)
    model = HybridObjective(features, settings, log_prior).to(device)
    output = args.output_dir
    shared = output / "shared.pt"
    shared_fingerprint = dict(fingerprint, phase="shared")
    if shared.is_file():
        state = torch.load(shared, map_location="cpu", weights_only=True)
        if state["fingerprint"] != shared_fingerprint:
            raise ValueError("Shared checkpoint has a different fingerprint")
        shared_epochs = len(state["losses"])
        del state
    else:
        shared_epochs = 0
    if shared_epochs < COMMON_EPOCHS:
        train(model, rows, labels, settings, shared, shared_fingerprint, COMMON_EPOCHS, semi=False)
    shared_hash = file_hash(shared)
    test_rows = len(inputs.ids) + positions(inputs.test_ids, inputs.sample_ids, "test")
    for phase, weight in (("pure", 0.0), ("hybrid", BCE_WEIGHT)):
        folder = output / phase
        branch_checkpoint = folder / "checkpoint.pt"
        branch_fingerprint = dict(fingerprint, phase=phase, shared_checkpoint_sha256=shared_hash)
        saved_results = folder / "metrics.json"
        if saved_results.is_file():
            report = json.loads(saved_results.read_text())
            if report["fingerprint"] != branch_fingerprint:
                raise ValueError(f"{folder}: predictions have a different fingerprint")
            if all((folder / name).is_file() and file_hash(folder / name) == digest
                   for name, digest in report["files_sha256"].items()):
                print(f"Verified completed {phase} predictions", flush=True)
                continue
        fork_checkpoint(shared, branch_checkpoint, shared_fingerprint, branch_fingerprint)
        model.bce_weight = weight
        print(f"Training {phase}: BCE weight {weight}", flush=True)
        losses, epoch_seconds = train(model, rows, labels, settings, branch_checkpoint,
                                      branch_fingerprint, settings.epochs, semi=False)
        inference_seed = args.model_seed * 1000 + args.fold
        validation, fields = score(model, hold, 1, settings.scoring_batch, inference_seed, log_prior)
        write_npz(folder / "oof.npz", id=inputs.ids[hold], y=inputs.y[hold], fold=inputs.folds[hold],
                  log_odds=validation, field_llr=fields, attrition=expit(validation))
        files = ["oof.npz"]
        if args.seed == 42:
            test, fields = score(model, test_rows, 1, settings.scoring_batch, inference_seed + 500, log_prior)
            write_npz(folder / "test.npz", id=inputs.sample_ids, log_odds=test,
                      field_llr=fields, attrition=expit(test))
            files.append("test.npz")
        auc = float(roc_auc_score(inputs.y[hold], validation))
        write_json(saved_results, dict(fingerprint=branch_fingerprint, oof_auc=auc,
                                       epochs_completed=len(losses), losses=losses, epoch_seconds=epoch_seconds,
                                       files_sha256={name: file_hash(folder / name) for name in files}))
        print(f"{phase} fold {args.fold} AUC {auc:.9f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--model-seed", type=int, default=31)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.folds = args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
