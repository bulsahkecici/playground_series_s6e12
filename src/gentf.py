"""Train the full-scale GenTF control or its masked, semi-supervised variant."""

import argparse
from dataclasses import asdict, dataclass
import fcntl
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F

from experiment import (
    FOLDS, ROOT, SEEDS, atomic_write, file_hash, id_hash, load_inputs, package_versions,
    positions, write_json, write_npz,
)
from gentf_field_llr import canonical_slot_llr


MASK = -1


@dataclass(frozen=True)
class Settings:
    epochs: int = 20
    width: int = 256
    layers: int = 6
    heads: int = 8
    training_batch: int = 1024
    scoring_batch: int = 2048
    learning_rate: float = 0.002
    validation_orders: int = 32
    test_orders: int = 16


def tokenize_fields(frame):
    columns, field_slots = [], []
    for name, series in frame.items():
        if series.dtype.kind == "f":
            ticks = np.rint(series.to_numpy() * 10).astype(np.int64)
            parts = (ticks // 10, ticks % 10)
        elif name == "monthly_income":
            income = series.to_numpy(dtype=np.int64)
            large = income >= 10_000
            parts = (np.where(large, income // 100, income // 10) + 100_000 * large,
                     np.where(large, income % 100, income % 10) + 1_000 * large)
        else:
            parts = (series.astype(str),)
        slots = []
        for part in parts:
            slots.append(len(columns))
            columns.append(pd.factorize(part)[0])
        field_slots.append(slots)
    sizes = [int(column.max()) + 1 for column in columns]
    offsets = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
    values = np.stack([column + offset for column, offset in zip(columns, offsets, strict=True)], axis=1)
    return values, field_slots, sizes, offsets


class Features:
    def __init__(self, train, test, device):
        frame = pd.concat([train, test], ignore_index=True)
        if frame.isna().to_numpy().any():
            raise ValueError("GenTF features contain missing values")
        tokens, field_slots, sizes, offsets = tokenize_fields(frame)
        self.tokens = torch.as_tensor(tokens, dtype=torch.long, device=device)
        self.slots = len(sizes)
        self.vocab = 2 + sum(sizes)
        self.device = device
        self.names = [name if len(slots) == 1 else f"{name}:{part}" for name, slots in
                      zip(frame, field_slots, strict=True) for part in range(len(slots))]
        self.valid = torch.full((self.slots, self.vocab), -1e4, device=device)
        for slot, (offset, size) in enumerate(zip(offsets, sizes, strict=True)):
            self.valid[slot, offset:offset + size] = 0
        self.field_slots = torch.full((len(field_slots), 2), -1, dtype=torch.long, device=device)
        for field, slots in enumerate(field_slots):
            self.field_slots[field, :len(slots)] = torch.as_tensor(slots, device=device)
        self.sequence_order = torch.arange(self.field_slots.numel(), device=device)

    def orders(self, count, generator=None):
        permutation = torch.rand(count, len(self.field_slots), device=self.device, generator=generator).argsort(1)
        mapped = self.field_slots[permutation].reshape(count, -1)
        sort_key = (mapped < 0).long() * mapped.shape[1] + self.sequence_order
        return mapped.gather(1, sort_key.argsort(1))[:, :self.slots]


class GenTF(nn.Module):
    def __init__(self, features, settings, *, semi):
        super().__init__()
        width, slots = settings.width, features.slots
        self.data = features
        self.tokens = nn.Embedding(features.vocab, width)
        self.slots = nn.Embedding(slots, width)
        self.positions = nn.Embedding(slots + 1, width)
        layer = nn.TransformerEncoderLayer(
            width, settings.heads, 4 * width, 0.1, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, settings.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, features.vocab)
        self.register_buffer("causal", torch.triu(torch.full((slots, slots), float("-inf")), diagonal=1))
        # An input-only embedding leaves the two variants' other initial weights identical.
        self.mask_embedding = nn.Parameter(torch.zeros(width)) if semi else None

    def forward(self, rows, conditioning, order, *, use_mask=False):
        targets = self.data.tokens[rows].gather(1, order)
        inputs = torch.cat((conditioning.clamp_min(0)[:, None], targets[:, :-1]), dim=1)
        embed = self.tokens(inputs)
        if use_mask:
            masked = torch.where(conditioning[:, None] == MASK, self.mask_embedding, embed[:, 0])
            embed = torch.cat((masked[:, None], embed[:, 1:]), dim=1)
        encoded = embed + self.slots(order) + self.positions.weight[:self.data.slots]
        states = self.norm(self.encoder(encoded, mask=self.causal, is_causal=True))
        logits = self.head(states).float() + self.data.valid[order]
        # The conditioning token itself is never a target, even on labeled rows.
        return -F.cross_entropy(
            logits.reshape(-1, self.data.vocab), targets.reshape(-1), reduction="none",
        ).reshape(len(rows), self.data.slots)


def accelerator_rng(device):
    if device.type == "cpu":
        return None
    return getattr(torch, device.type)


def training_plan(inputs, fit, semi):
    if len(fit) == 0 or len(np.unique(fit)) != len(fit) or fit.min() < 0 or fit.max() >= len(inputs.ids):
        raise ValueError("Invalid labeled fitting indices")
    conditioning = np.full(len(inputs.ids) + len(inputs.test_ids), MASK, dtype=np.int64)
    conditioning[fit] = inputs.y[fit]
    rows = np.arange(len(conditioning)) if semi else fit
    return rows, conditioning


def train(model, rows, conditioning, settings, checkpoint, fingerprint, stop, *, semi):
    device = model.data.device
    training = torch.as_tensor(rows, device=device)
    labels = torch.as_tensor(conditioning, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=0.01)
    steps = len(training) // settings.training_batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, settings.learning_rate, total_steps=settings.epochs * steps, pct_start=0.05,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type != "cpu")
    accelerator = accelerator_rng(device)
    losses, epoch_seconds = [], []
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Checkpoint does not match inputs, settings, code and device")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        if accelerator is not None:
            accelerator.set_rng_state(state["accelerator_rng"])
        losses, epoch_seconds = state["losses"], state["epoch_seconds"]
        if len(losses) != len(epoch_seconds) or not 1 <= len(losses) <= settings.epochs:
            raise ValueError("Invalid epoch history in checkpoint")
        print(f"Restored epoch {len(losses)}/{settings.epochs}", flush=True)

    model.train()
    for epoch in range(len(losses), min(stop, settings.epochs)):
        started = perf_counter()
        order = training[torch.randperm(len(training), device=device)]
        total = torch.zeros((), device=device)
        for step, batch in enumerate(order[:steps * settings.training_batch].split(settings.training_batch), 1):
            optimizer.zero_grad(set_to_none=True)
            slots = model.data.orders(len(batch))
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type != "cpu"):
                loss = -model(batch, labels[batch], slots, use_mask=semi).sum(dim=1).mean() / model.data.slots
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.detach()
            if step == 1 or step % 100 == 0:
                print(f"Epoch {epoch + 1}, batch {step}/{steps}, {perf_counter() - started:.1f}s", flush=True)
        value = (total / steps).item()
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite GenTF training loss")
        losses.append(value)
        epoch_seconds.append(perf_counter() - started)
        state = dict(
            fingerprint=fingerprint, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), cpu_rng=torch.get_rng_state(),
            accelerator_rng=accelerator.get_rng_state() if accelerator is not None else None,
            losses=losses, epoch_seconds=epoch_seconds,
        )
        atomic_write(checkpoint, lambda stream: torch.save(state, stream))
        print(f"Epoch {epoch + 1}/{settings.epochs}: loss {value:.5f}, {epoch_seconds[-1]:.1f}s; checkpoint saved", flush=True)
    return losses, epoch_seconds


@torch.inference_mode()
def score(model, rows, orders, batch_size, seed, log_prior):
    model.eval()
    device = model.data.device
    generator = torch.Generator(device=device).manual_seed(seed)
    llr = np.empty((len(rows), model.data.slots), dtype=np.float32)
    totals = np.empty(len(rows), dtype=np.float32)
    for offset in range(0, len(rows), batch_size):
        batch = torch.as_tensor(rows[offset:offset + batch_size], device=device)
        zero, one = torch.zeros_like(batch), torch.ones_like(batch)
        fields = torch.zeros((len(batch), model.data.slots), device=device)
        combined = torch.zeros(len(batch), device=device)
        for _ in range(orders):
            slots = model.data.orders(len(batch), generator)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type != "cpu"):
                positive, negative = model(batch, one, slots), model(batch, zero, slots)
            fields += canonical_slot_llr(positive, negative, slots)
            combined += positive.sum(1) - negative.sum(1)
        end = offset + len(batch)
        llr[offset:end] = (fields / orders).cpu().numpy()
        totals[offset:end] = (combined / orders).cpu().numpy()
        if offset == 0 or (offset // batch_size + 1) % 20 == 0:
            print(f"Scored {end:,}/{len(rows):,} rows", flush=True)
    np.testing.assert_allclose(llr.sum(axis=1, dtype=np.float64), totals, atol=5e-5, rtol=0)
    return totals.astype(np.float64) + log_prior, llr


def run(args, settings=Settings()):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    inputs = load_inputs(args.data_dir, args.folds, features=True)
    fold_key = 5 if args.kind == "full" else args.fold
    if args.kind == "full":
        fit, cal, hold = np.arange(len(inputs.ids)), np.empty(0, dtype=int), np.empty(0, dtype=int)
    else:
        fit, cal, hold = inputs.split(args.seed, args.fold, calibration=args.kind == "calibration")
    labeled_id = inputs.ids[fit]
    rows, conditioning = training_plan(inputs, fit, args.semi)
    accelerator = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else
        platform.processor() or device.type
    )
    fingerprint = dict(
        input_sha256=inputs.hashes, fold_seed=args.seed, fold=args.fold, model_seed=args.model_seed,
        kind=args.kind, settings=asdict(settings), semi=args.semi, device=str(device), accelerator=accelerator,
        versions=package_versions("torch", "numpy", "pandas", "scikit-learn", "scipy"),
        code_sha256={name: file_hash(Path(__file__).with_name(name))
                     for name in ("gentf.py", "experiment.py", "gentf_field_llr.py")},
        base_fit_id_sha256=id_hash(labeled_id), calibration_id_sha256=id_hash(inputs.ids[cal]),
        labeled_fit_y_sha256=id_hash(inputs.y[fit]),
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = output / "metrics.json"
        if record.is_file():
            completed = json.loads(record.read_text())
            if completed["fingerprint"] != fingerprint:
                raise ValueError("Completed output has a different fingerprint")
            files = completed["files_sha256"]
            if all((output / name).is_file() and file_hash(output / name) == value for name, value in files.items()):
                print(f"Verified completed run {output}", flush=True)
                return completed
        print(f"{accelerator}: {len(fit):,} labeled and {len(rows) - len(fit):,} masked training rows", flush=True)
        data = Features(inputs.train, inputs.test, device)
        torch.manual_seed(args.model_seed * 100 + fold_key)
        model = GenTF(data, settings, semi=args.semi).to(device)
        losses, epoch_seconds = train(
            model, rows, conditioning, settings, output / "checkpoint.pt", fingerprint,
            args.stop_after_epoch or settings.epochs, semi=args.semi,
        )
        report = dict(
            fingerprint=fingerprint, **fingerprint, epochs_completed=len(losses), fit_rows=len(fit),
            masked_rows=len(rows) - len(fit), train_loss_by_epoch=losses,
            epoch_seconds=epoch_seconds, train_seconds=sum(epoch_seconds),
            estimated_train_seconds=epoch_seconds[0] * settings.epochs,
            field_slots=data.names, vocabulary=data.vocab,
        )
        if len(losses) < settings.epochs:
            write_json(output / "progress.json", report)
            return report
        log_prior = float(np.log(inputs.y[fit].mean() / (1 - inputs.y[fit].mean())))
        report["log_prior"] = log_prior
        inference_seed = args.model_seed * 1000 + fold_key
        files = []
        if args.kind != "full":
            started = perf_counter()
            eval_rows = np.r_[cal, hold]
            values, fields = score(model, eval_rows, settings.validation_orders,
                                   settings.scoring_batch, inference_seed, log_prior)
            extras = dict(base_fit_id=labeled_id) if args.kind == "calibration" else dict(
                y=inputs.y[hold], fold=inputs.folds[hold],
            )
            name = "predictions.npz" if args.kind == "calibration" else "oof.npz"
            prediction = output / name
            write_npz(prediction, id=inputs.ids[eval_rows], log_odds=values, attrition=expit(values),
                      field_llr=fields, **extras)
            report.update(oof_auc=float(roc_auc_score(inputs.y[hold], values[len(cal):])),
                          output_sha256=file_hash(prediction), validation_seconds=perf_counter() - started)
            files.append(name)
        if args.kind != "calibration":
            started = perf_counter()
            test_rows = len(inputs.ids) + positions(inputs.test_ids, inputs.sample_ids, "test")
            values, fields = score(model, test_rows, settings.test_orders,
                                   settings.scoring_batch, inference_seed + 500, log_prior)
            write_npz(output / "test.npz", id=inputs.sample_ids, log_odds=values,
                      attrition=expit(values), field_llr=fields)
            files.append("test.npz")
            report["test_seconds"] = perf_counter() - started
        report["files_sha256"] = {name: file_hash(output / name) for name in files}
        write_json(record, report)
        (output / "progress.json").unlink(missing_ok=True)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--model-seed", type=int, default=21)
    parser.add_argument("--kind", choices=("fold", "calibration", "full"), default="fold")
    parser.add_argument("--semi", action="store_true")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--folds", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.kind == "full") != (args.fold is None):
        parser.error("Supply --fold for fold and calibration jobs only")
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= Settings().epochs:
        parser.error("--stop-after-epoch must be within the fixed training schedule")
    args.folds = args.folds or ROOT / f"artifacts/folds/stratified5_seed{args.seed}.csv"
    report = run(args)
    print(json.dumps({key: report.get(key) for key in ("epochs_completed", "estimated_train_seconds", "oof_auc")},
                     indent=2))


if __name__ == "__main__":
    main()
