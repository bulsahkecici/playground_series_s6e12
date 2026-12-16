"""Train one HALNet-inspired additive member on a packaged S6E12 split."""

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logit, ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from compare_pipelines import cross_fitted_rates, encode_keys
from experiment import atomic_write


SOURCE = "https://www.kaggle.com/code/omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet?scriptVersionId=380910677"
FOLDS = 5
EPOCHS = 10
BATCH = 2048
LEARNING_RATE = 0.002
EMA_DECAY = 0.999
MODEL_SEED = 31
TE_SMOOTHING = 100
INNER_FOLDS = 4
BLEND_WEIGHT = 0.10
PAIR_REASONS = {
    ("engagement_score", "performance_rating"): "Compare engagement within observed performance levels.",
    ("engagement_score", "salary_hike_pct"): "Separate engagement from differences in pay progression.",
    ("overtime_hours_per_week", "work_life_balance_score"): "Measure balance at comparable workload.",
    ("manager_support_score", "performance_rating"): "Measure support within performance levels.",
    ("overtime_hours_per_week", "burnout_score"): "Separate reported burnout from workload.",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_work(work, seed):
    reference_path = f"reference/seed{seed}.npz"
    manifest = json.loads((work / "inputs.json").read_text(encoding="utf-8"))["sha256"]
    hashes = {}
    for name in ("data/train.csv", "data/test.csv", reference_path):
        hashes[name] = sha256(work / name)
        if hashes[name] != manifest.get(name):
            raise ValueError(f"Input hash differs for {name}.")

    train = pd.read_csv(work / "data/train.csv")
    test = pd.read_csv(work / "data/test.csv")
    train_id = train.pop("id").to_numpy(dtype=np.int64)
    test_id = test.pop("id").to_numpy(dtype=np.int64)
    target = train.pop("attrition")
    if set(target) != {"Yes", "No"}:
        raise ValueError("Expected Yes and No target labels.")
    labels = target.eq("Yes").to_numpy(dtype=np.int8)
    if train.shape[1] != 27 or not train.columns.equals(test.columns):
        raise ValueError("Unexpected feature schema.")
    if len(np.unique(np.r_[train_id, test_id])) != len(train_id) + len(test_id):
        raise ValueError("Competition IDs must be unique and disjoint.")
    features = pd.concat([train, test], ignore_index=True)
    if features.isna().to_numpy().any():
        raise ValueError("Unexpected missing features.")

    with np.load(work / reference_path, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["id"], train_id)
        np.testing.assert_array_equal(reference["y"], labels)
        folds = reference["fold"]
        baseline = reference["attrition"]
    if folds.shape != labels.shape or set(folds) != set(range(FOLDS)):
        raise ValueError("The reference must cover every train ID using five folds.")
    if baseline.shape != labels.shape or not np.isfinite(baseline).all() or not ((0 <= baseline) & (baseline <= 1)).all():
        raise ValueError("The paired reference probabilities are invalid.")
    return features, labels, folds, train_id, test_id, baseline, hashes


def pair_levels(values, fit):
    if pd.api.types.is_numeric_dtype(values) and values.iloc[fit].nunique() > 8:
        cutoffs = np.unique(np.quantile(values.to_numpy()[fit], np.arange(1, 8) / 8))
        return np.searchsorted(cutoffs, values.to_numpy(), side="right")
    return pd.factorize(values, use_na_sentinel=False)[0]


def prepare_features(frame, labels, fit, evaluate):
    numeric_columns = list(frame.select_dtypes(include="number"))
    expanded = {}
    penalties = [300] * len(frame.columns)
    for name in numeric_columns:
        if frame[name].dtype.kind == "f":
            tenths = np.rint(frame[name].to_numpy() * 10).astype(np.int64)
            expanded[f"{name}_integer"] = tenths // 10
            expanded[f"{name}_tenths"] = tenths % 10
            penalties.extend([150, 100])

    income = frame["monthly_income"].to_numpy(dtype=np.int64)
    expanded["income_band"] = income // 250
    expanded["income_last_two_digits"] = income % 100
    penalties.extend([150, 100])
    pair_fields = {field for pair in PAIR_REASONS for field in pair}
    grouped = {field: pair_levels(frame[field], fit) for field in pair_fields}
    for left, right in PAIR_REASONS:
        a, b = grouped[left], grouped[right]
        expanded[f"{left}_x_{right}"] = a * (b.max() + 1) + b
        penalties.append(3000)

    keys = frame.assign(**expanded)
    codes, sizes = encode_keys(keys)
    offsets = np.r_[0, np.cumsum(sizes[:-1])]
    support = []
    for column, (size, penalty) in enumerate(zip(sizes, penalties)):
        counts = np.bincount(codes[fit, column], minlength=size)
        support.append(np.sqrt(counts / (counts + penalty)))
    support = np.concatenate(support).astype(np.float32)

    fit_te, eval_te = cross_fitted_rates(
        codes, sizes, labels, fit, evaluate, smoothing=TE_SMOOTHING, inner_folds=INNER_FOLDS, seed=MODEL_SEED,
    )
    fit_te = logit(np.clip(fit_te, 1e-5, 1 - 1e-5))
    eval_te = logit(np.clip(eval_te, 1e-5, 1 - 1e-5))
    center, scale = fit_te.mean(axis=0), np.maximum(fit_te.std(axis=0), 0.10)
    fit_te = (fit_te - center) / scale
    eval_te = (eval_te - center) / scale

    numeric = frame[numeric_columns].to_numpy(dtype=np.float32)
    center = numeric[fit].mean(axis=0)
    scale = np.maximum(numeric[fit].std(axis=0), 1e-4)
    fit_num = np.clip((numeric[fit] - center) / scale, -6, 6)
    eval_num = np.clip((numeric[evaluate] - center) / scale, -6, 6)
    fit_inputs = (fit_num, codes[fit] + offsets, fit_te)
    eval_inputs = (eval_num, codes[evaluate] + offsets, eval_te)
    return fit_inputs, eval_inputs, support, list(keys.columns)


class AdditiveLookup(nn.Module):
    def __init__(self, numeric_size, key_count, support, prior):
        super().__init__()
        self.register_buffer("support", torch.as_tensor(support))
        self.intercept = nn.Parameter(torch.tensor(float(logit(prior)), dtype=torch.float32))
        self.lookups = nn.Embedding(len(support), 1)
        self.frequency = nn.Parameter(torch.randn(numeric_size, 8) * 0.5)
        self.curves = nn.Parameter(torch.zeros(numeric_size, 16))
        self.linear = nn.Linear(numeric_size + key_count, 1, bias=False)
        self.residual = nn.Sequential(
            nn.Linear(numeric_size * 2 + key_count * 2, 96), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(96, 48), nn.SiLU(), nn.Dropout(0.10), nn.Linear(48, 1),
        )
        nn.init.zeros_(self.lookups.weight)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, numeric, keys, te):
        effects = self.lookups(keys).squeeze(-1) * self.support[keys]
        angles = numeric.unsqueeze(-1) * self.frequency
        wave = torch.cat((angles.sin(), angles.cos()), dim=-1)
        smooth = (wave * self.curves).sum(dim=-1)
        linear = self.linear(torch.cat((numeric, te), dim=1)).squeeze(-1)
        correction = self.residual(torch.cat((numeric, te, effects, smooth), dim=1)).squeeze(-1)
        return self.intercept + effects.sum(dim=1) + smooth.sum(dim=1) + linear + correction


def train_model(inputs, labels, support, seed, device, *, checkpoint=None, fingerprint=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    features = tuple(torch.as_tensor(values, device=device) for values in inputs)
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device)
    model = AdditiveLookup(inputs[0].shape[1], inputs[1].shape[1], support, labels.mean()).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    steps = (len(labels) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * steps, eta_min=LEARNING_RATE / 10)
    losses = []
    updates = 0
    accelerator = getattr(torch, device.type) if device.type != "cpu" else None
    if checkpoint is not None and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["fingerprint"] != fingerprint:
            raise ValueError(f"{checkpoint}: data or training configuration changed")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if accelerator is not None:
            accelerator.set_rng_state(saved["accelerator_rng"])
        losses, updates = saved["losses"], saved["updates"]
        if not 0 < len(losses) <= EPOCHS or updates != len(losses) * steps:
            raise ValueError(f"{checkpoint}: inconsistent training history")
        print(f"Resumed HALNet after epoch {len(losses)}/{EPOCHS}", flush=True)
    for epoch in range(len(losses), EPOCHS):
        model.train()
        total_loss = torch.zeros((), device=device)
        order = torch.as_tensor(rng.permutation(len(labels)), device=device)
        for rows in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*(values[rows] for values in features))
            loss = F.binary_cross_entropy_with_logits(logits, targets[rows])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            updates += 1
            decay = min(EMA_DECAY, updates / (updates + 10))
            with torch.no_grad():
                for moving, current in zip(ema.parameters(), model.parameters()):
                    moving.lerp_(current, 1 - decay)
                total_loss += loss.detach() * len(rows)
        average = float(total_loss.item() / len(labels))
        if not np.isfinite(average):
            raise ValueError("Non-finite training loss.")
        losses.append(average)
        if checkpoint is not None:
            saved = dict(fingerprint=fingerprint, model=model.state_dict(), ema=ema.state_dict(),
                         optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                         numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         accelerator_rng=accelerator.get_rng_state() if accelerator is not None else None,
                         losses=losses, updates=updates)
            atomic_write(checkpoint, lambda stream: torch.save(saved, stream))
        print(f"Epoch {epoch + 1}/{EPOCHS} train log loss {average:.6f}", flush=True)
    return ema, losses


@torch.inference_mode()
def score(model, inputs, device):
    result = []
    for start in range(0, len(inputs[0]), BATCH * 2):
        batch = slice(start, start + BATCH * 2)
        scores = model(*(torch.as_tensor(values[batch], device=device) for values in inputs))
        result.append(scores.cpu().numpy().astype(np.float64))
    values = np.concatenate(result)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite inference log odds.")
    return values


def select_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def normal_ranks(values):
    return ndtri((rankdata(values) - 0.5) / len(values))


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    device = select_device(args.device)
    torch.set_num_threads(args.threads)
    start = perf_counter()
    frame, labels, folds, train_id, test_id, baseline, hashes = load_work(args.work, args.seed)
    fit, hold = np.flatnonzero(folds != args.fold), np.flatnonzero(folds == args.fold)
    evaluate = np.r_[hold, len(labels) + np.arange(len(test_id))] if args.seed == 42 else hold
    fit_inputs, eval_inputs, support, keys = prepare_features(frame, labels, fit, evaluate)
    model_seed = MODEL_SEED + args.fold
    versions = {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__}
    code_hashes = {name: sha256(Path(__file__).with_name(name)) for name in
                   ("halnet_member.py", "compare_pipelines.py")}
    fingerprint = dict(inputs=hashes, code=code_hashes, versions=versions, seed=args.seed,
                       model_seed=model_seed, fold=args.fold, device=str(device), threads=args.threads)
    train_started = perf_counter()
    model, losses = train_model(fit_inputs, labels[fit], support, model_seed, device,
                                checkpoint=args.checkpoint, fingerprint=fingerprint)
    train_seconds = perf_counter() - train_started
    predictions = score(model, eval_inputs, device)
    validation = predictions[:len(hold)]
    auc = float(roc_auc_score(labels[hold], validation))
    base_auc = float(roc_auc_score(labels[hold], baseline[hold]))
    blend = (1 - BLEND_WEIGHT) * normal_ranks(baseline[hold]) + BLEND_WEIGHT * normal_ranks(validation)
    blend_auc = float(roc_auc_score(labels[hold], blend))
    report = {
        "fold_seed": args.seed, "fold": args.fold, "model_seed": model_seed,
        "fit_rows": len(fit), "val_rows": len(hold), "test_rows": len(predictions) - len(hold),
        "auc": auc, "base_auc": base_auc, "blend_weight": BLEND_WEIGHT, "blend_auc": blend_auc,
        "delta": blend_auc - base_auc, "device": str(device), "source_inspiration": SOURCE,
        "epochs": EPOCHS, "ema_max_decay": EMA_DECAY, "learning_rate": LEARNING_RATE, "batch_size": BATCH,
        "te_smoothing": TE_SMOOTHING, "inner_folds": INNER_FOLDS, "keys": keys,
        "pairs": [{"fields": pair, "reason": reason} for pair, reason in PAIR_REASONS.items()],
        "train_loss_by_epoch": losses, "train_seconds": train_seconds, "seconds": perf_counter() - start,
        "input_sha256": hashes, "code_sha256": code_hashes, "versions": versions,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.output_dir.name}-", dir=args.output_dir.parent) as temporary:
        output = Path(temporary) / "complete"
        output.mkdir()
        pd.DataFrame({
            "id": train_id[hold], "fold": folds[hold], "target": labels[hold], "log_odds": validation,
        }).to_csv(output / "halnet_val.csv", index=False)
        if args.seed == 42:
            pd.DataFrame({"id": test_id, "fold": args.fold, "log_odds": predictions[len(hold):]}).to_csv(
                output / "halnet_test.csv", index=False,
            )
        (output / "halnet_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        output.rename(args.output_dir)
    print(f"Fold {args.fold} AUC {auc:.9f}, 10% paired delta {blend_auc - base_auc:+.9f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(7, 42), required=True)
    parser.add_argument("--fold", type=int, choices=range(FOLDS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, help="Save and resume after each completed epoch")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.checkpoint is None:
        run(args)
    else:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with args.checkpoint.with_suffix(args.checkpoint.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)


if __name__ == "__main__":
    main()
