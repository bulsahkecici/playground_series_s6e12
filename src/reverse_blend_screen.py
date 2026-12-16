"""Screen fixed reverse-order GenTF blends and verify the selected blend on seed 7."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

from baseline import clean_references, normal
from experiment import (
    FOLDS, ROOT, RUNS, checked, file_hash, load_inputs, package_versions,
    paired_metrics, positions, read_predictions, reference_paths, write_json, write_run,
)


@dataclass(frozen=True)
class Blend:
    name: str
    reverse_weight: float = 0.10
    xgb_weight: float = 0.0
    reverse_clip: float | None = None
    center_weight: float = 0.0

    def predict(self, base, reverse, xgb):
        difference = reverse - base
        if self.reverse_clip is not None:
            difference = np.clip(difference, -self.reverse_clip, self.reverse_clip)
        weight = self.reverse_weight + self.center_weight * np.exp(-0.5 * base**2)
        return ndtr(base + weight * difference + self.xgb_weight * (xgb - base))


REFERENCE = Blend("reverse_10")
CANDIDATES = (
    Blend("reverse_05", reverse_weight=0.05),
    Blend("reverse_15", reverse_weight=0.15),
    Blend("reverse_20", reverse_weight=0.20),
    Blend("reverse_25", reverse_weight=0.25),
    Blend("reverse_30", reverse_weight=0.30),
    Blend("reverse_clipped_010", reverse_weight=0.20, reverse_clip=0.10),
    Blend("reverse_clipped_020", reverse_weight=0.20, reverse_clip=0.20),
    Blend("reverse_center", reverse_weight=0.12, center_weight=0.12),
    Blend("reverse_10_xgb_075", xgb_weight=0.075),
    Blend("reverse_10_xgb_15", xgb_weight=0.15),
    Blend("reverse_20_xgb_075", reverse_weight=0.20, xgb_weight=0.075),
    Blend("reverse_20_xgb_15", reverse_weight=0.20, xgb_weight=0.15),
)
MIN_DISCOVERY_GAIN = 0.000020
MIN_FOLD_WINS = 4


def verify_file(path, expected):
    digest = file_hash(path)
    if digest != expected:
        raise ValueError(f"{path}: archived digest mismatch")
    return digest


def fold_normal(values, folds):
    result = np.empty_like(values, dtype=np.float64)
    for fold in FOLDS:
        hold = folds == fold
        result[hold] = normal(values[hold])
    return result


def load_oof(seed):
    inputs = load_inputs(ROOT / "data", ROOT / f"artifacts/folds/stratified5_seed{seed}.csv")
    fixed, fallback, sources = clean_references(inputs, seed)
    reverse_path = reference_paths(seed)[1]
    reverse_manifest = RUNS / "gentf_fixed_order/verification.json"
    reverse_run = json.loads(reverse_manifest.read_text())
    if sources[str(reverse_path)] != reverse_run["splits"][str(seed)]["oof_sha256"]:
        raise ValueError(f"{reverse_path}: archived digest mismatch")
    reverse = read_predictions(reverse_path, inputs.ids, y=inputs.y, folds=inputs.folds,
                               key="fixed_order_log_odds")

    xgb_directory = RUNS / f"xgb_value_te_seed{seed}"
    xgb_manifest = xgb_directory / "metrics.json"
    xgb_run = json.loads(xgb_manifest.read_text())
    if xgb_run["input_sha256"] != inputs.hashes:
        raise ValueError(f"{xgb_manifest}: different data or folds")
    xgb_path = xgb_directory / "oof.npz"
    xgb = read_predictions(xgb_path, inputs.ids, y=inputs.y, folds=inputs.folds)
    if not np.isclose(roc_auc_score(inputs.y, xgb), xgb_run["oof_auc"], rtol=0, atol=1e-12):
        raise ValueError(f"{xgb_path}: saved XGBoost AUC mismatch")
    scores = tuple(fold_normal(values, inputs.folds) for values in (fixed, reverse, xgb))
    np.testing.assert_allclose(REFERENCE.predict(*scores), fallback, rtol=0, atol=1e-15)
    sources.update({str(path): file_hash(path) for path in (reverse_manifest, xgb_manifest, xgb_path)})
    return inputs, scores, fallback, sources


def load_test(inputs):
    reverse_directory = RUNS / "gentf_fixed_order"
    archived = reverse_directory / "submission.csv"
    manifest = reverse_directory / "verification.json"
    sources = {str(archived): verify_file(archived, json.loads(manifest.read_text())["submission_sha256"])}
    base_directory = RUNS / "gentf_bag_seed42/alternative"
    base_path = base_directory / "submission.csv"
    base_manifest = base_directory / "metrics.json"
    sources[str(base_path)] = verify_file(base_path, json.loads(base_manifest.read_text())["output_sha256"]["submission.csv"])
    base = read_predictions(base_path, inputs.sample_ids)

    reverse = []
    for fold in FOLDS:
        directory = reverse_directory / f"seed42_fold{fold}"
        finished = json.loads((directory / "finished").read_text())
        path = directory / "gentf_full_test.csv"
        sources[str(path)] = verify_file(path, finished["sha256"][path.name])
        table = pd.read_csv(path, float_precision="round_trip")
        if not table.fold.eq(fold).all():
            raise ValueError(f"{path}: unexpected fold")
        order = positions(table.id, inputs.sample_ids, path)
        reverse.append(checked(table.log_odds.to_numpy()[order], len(order), path, probability=False))
    xgb_path = RUNS / "xgb_value_te_seed42/test.npz"
    xgb = read_predictions(xgb_path, inputs.sample_ids)
    sources[str(xgb_path)] = file_hash(xgb_path)

    scores = tuple(map(normal, (base, np.mean(reverse, axis=0), xgb)))
    np.testing.assert_allclose(REFERENCE.predict(*scores), read_predictions(archived, inputs.sample_ids),
                               rtol=0, atol=1e-15)
    return scores, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    versions = package_versions("numpy", "pandas", "scipy", "scikit-learn")
    protocol = dict(discovery_seed=42, validation_seed=7, min_discovery_gain=MIN_DISCOVERY_GAIN,
                    min_folds_better=MIN_FOLD_WINS, reference=asdict(REFERENCE),
                    candidates=[asdict(candidate) for candidate in CANDIDATES],
                    script_sha256=file_hash(Path(__file__)), versions=versions)
    write_json(args.output_dir / "protocol.json", protocol)

    inputs, scores, fallback, sources = load_oof(42)
    discovery = {}
    for candidate in CANDIDATES:
        result = paired_metrics(inputs.y, inputs.folds, candidate.predict(*scores), fallback)
        discovery[candidate.name] = result
        print(f"{candidate.name}: {result['oof_auc']:.9f}, {result['delta']:+.9f}, "
              f"{result['folds_better']}/5", flush=True)
    selected = max(CANDIDATES, key=lambda candidate: discovery[candidate.name]["delta"])
    promoted = [candidate for candidate in CANDIDATES if (
        discovery[candidate.name]["delta"] >= MIN_DISCOVERY_GAIN
        and discovery[candidate.name]["folds_better"] >= MIN_FOLD_WINS
    )]
    selection = max(promoted, key=lambda candidate: discovery[candidate.name]["delta"], default=None)
    write_json(args.output_dir / "discovery.json", dict(
        input_sha256=inputs.hashes, sources=sources, results=discovery,
        selection=asdict(selection) if selection else None, highest_auc=selected.name,
    ))
    if selection is None:
        return

    independent, validation_scores, validation_fallback, validation_sources = load_oof(7)
    validation = paired_metrics(independent.y, independent.folds, selection.predict(*validation_scores),
                                validation_fallback)
    report = dict(settings=asdict(selection), discovery=discovery[selection.name], validation=validation,
                  discovery_sources=sources, validation_sources=validation_sources,
                  validation_input_sha256=independent.hashes, versions=versions)
    write_json(args.output_dir / "validation.json", dict(report, passes=validation["passes"]))
    print(f"seed 7 / {selection.name}: {validation['oof_auc']:.9f}, {validation['delta']:+.9f}, "
          f"{validation['folds_better']}/5", flush=True)
    if validation["passes"]:
        test_scores, test_sources = load_test(inputs)
        write_run(args.output_dir / "candidate", inputs, selection.predict(*scores),
                  selection.predict(*test_scores), dict(report, test_sources=test_sources))


if __name__ == "__main__":
    main()
