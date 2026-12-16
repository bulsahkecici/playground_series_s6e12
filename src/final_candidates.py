"""Verify audited S6E12 candidates and write the two local submission files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

from baseline import clean_references
from experiment import (
    ROOT, RUNS, SEEDS, atomic_write, file_hash, id_hash, load_inputs, package_versions, paired_metrics,
    read_predictions, write_json, write_run,
)
from stack import RankTransform, transform_pair


def audited_run(directory, inputs, seed):
    metrics_path = directory / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if (metrics["fold_seed"], metrics["mode"], metrics["eligible_for_final"], metrics["input_sha256"]) != (
        seed, "strict", True, inputs.hashes,
    ):
        raise ValueError(f"{directory}: expected an outer-isolated stack for seed {seed}")
    for name, expected in metrics["output_sha256"].items():
        if file_hash(directory / name) != expected:
            raise ValueError(f"{directory}: changed output {name}")
    oof = read_predictions(directory / "oof.npz", inputs.ids, y=inputs.y, folds=inputs.folds)
    fixed, _, sources = clean_references(inputs, seed)
    if metrics["baseline_sources"] != sources:
        raise ValueError(f"{directory}: fold-local reference provenance changed")
    result = paired_metrics(inputs.y, inputs.folds, oof, fixed)
    if not np.isclose(result["oof_auc"], metrics["oof_auc"], atol=1e-12, rtol=0):
        raise ValueError(f"{directory}: OOF AUC changed")
    return oof, result, metrics


def full_predictions(paths, member, key, inputs):
    if not paths:
        raise ValueError(f"Expected full-train output for {member}")
    if member == "gentf" and len(paths) not in (2, 3):
        raise ValueError("Full GenTF requires two or three completed models")
    if member != "gentf" and len(paths) != 1:
        raise ValueError(f"Expected one assembled full-train run for {member}")
    results, reports, model_seeds = [], [], set()
    for current in map(Path, paths):
        metrics = json.loads((current / "metrics.json").read_text())
        path = current / "test.npz"
        if (
            metrics["kind"] != "full" or metrics["base_fit_id_sha256"] != id_hash(inputs.ids)
            or metrics["labeled_fit_y_sha256"] != id_hash(inputs.y)
            or metrics["input_sha256"] != inputs.hashes
            or metrics["files_sha256"]["test.npz"] != file_hash(path)
        ):
            raise ValueError(f"{current}: full fit provenance differs")
        if member == "gentf":
            if metrics["settings"]["epochs"] != metrics["epochs_completed"] or metrics["model_seed"] in model_seeds:
                raise ValueError(f"{current}: incomplete or repeated GenTF model seed")
            model_seeds.add(metrics["model_seed"])
        elif metrics["model"] != member:
            raise ValueError(f"{current}: wrong full model")
        prediction_key = "log_odds" if member == "gentf" and key == "attrition" else key
        results.append(read_predictions(path, inputs.sample_ids, key=prediction_key))
        reports.append(dict(directory=str(current), sha256=file_hash(path)))
    values = np.mean(results, axis=0)
    if member == "gentf" and key == "attrition":
        values = expit(values)
    if member == "gentf":
        models = [json.loads((Path(path) / "metrics.json").read_text()) for path in paths]
        if len({(model["semi"], json.dumps(model["settings"], sort_keys=True)) for model in models}) != 1:
            raise ValueError("Full GenTF models must share the settings and training variant")
    return values, reports


def similarity(before, after):
    a, b = np.ravel(before), np.ravel(after)
    rho = float(spearmanr(a, b).statistic)
    result = dict(spearman=rho, investigate=rho < 0.995)
    if result["investigate"]:
        top_a, top_b = a >= np.quantile(a, 0.9), b >= np.quantile(b, 0.9)
        result.update(top_decile_overlap=float((top_a & top_b).sum() / top_a.sum()),
                      before_quantiles=np.quantile(a, [0.01, 0.5, 0.99]).tolist(),
                      after_quantiles=np.quantile(b, [0.01, 0.5, 0.99]).tolist())
    return result


def stack_test(metrics, inputs, full_runs, budget_limited):
    train, test, comparison, missing, probability_columns = [], [], {}, [], []
    offset = 0
    weights = np.asarray(metrics["test_settings"]["weights"])
    for member in metrics["members"]:
        name = member["name"]
        key = member["key"]
        oof_path, test_path = Path(member["oof"]), Path(member["test"])
        if file_hash(oof_path) != member["oof_sha256"] or file_hash(test_path) != member["test_sha256"]:
            raise ValueError(f"{name}: changed stack input")
        archived = read_predictions(oof_path, inputs.ids, y=inputs.y, folds=inputs.folds, key=key)
        fold_average = read_predictions(test_path, inputs.sample_ids, key=key)
        width = 1 if archived.ndim == 1 else archived.shape[1]
        if key == "attrition":
            probability_columns.extend(range(offset, offset + width))
        adjusted = fold_average
        family = name.split(":")[0].removesuffix("_fields")
        if family in ("gentf", "tabm", "realmlp") and np.any(np.abs(weights[offset:offset + width]) > 1e-12):
            paths = full_runs.get(family)
            if paths:
                adjusted, sources = full_predictions(paths, family, key, inputs)
                if file_hash(oof_path) != member["oof_sha256"]:
                    raise ValueError(f"{name}: changed OOF input")
                comparison[name] = dict(similarity(fold_average, adjusted), full_models=sources)
            elif budget_limited:
                missing.append(name)
            else:
                raise FileNotFoundError(f"{name}: verified full-train predictions required")
        train.append(archived)
        test.append(adjusted)
        offset += width
    train, test = np.column_stack(train), np.column_stack(test)
    method = metrics["method"]
    if method in ("logit", "normal"):
        _, values = transform_pair(train, test, method, np.asarray(probability_columns, dtype=int))
    else:
        values = RankTransform().fit(train).transform(test)
    return expit(values @ weights + metrics["test_settings"].get("intercept", 0)), comparison, missing


def audit_gate(audit_path):
    record = audit_path.read_text(encoding="utf-8")
    if "Durum: PASS" not in record.splitlines():
        raise ValueError("A passing independent leakage audit is required before exporting finalists")
    return file_hash(audit_path)


def legacy(inputs):
    definitions = [
        ("Ters sıralı GenTF kontrolü", RUNS / "gentf_fixed_order/submission.csv",
         {"%60/%40 ana aday": 0.90, "ters sıralı GenTF": 0.10}),
        ("Sabit %60/%40", RUNS / "gentf_bag_seed42/alternative/submission.csv",
         {"iki tohumlu GenTF": 0.60, "temel karışım": 0.40}),
    ]
    references = {seed: clean_references(inputs[seed], seed) for seed in SEEDS}
    archives = []
    for index, (label, submission, weights) in enumerate(definitions):
        pairs = []
        for seed in SEEDS:
            rows = inputs[seed]
            fixed, reverse, _ = references[seed]
            scores = reverse if index == 0 else fixed
            pairs.append((scores, paired_metrics(rows.y, rows.folds, scores, fixed)))
        sources = {f"seed{seed}": references[seed][2] for seed in SEEDS}
        archives.append(dict(name=label, weights=weights, results=pairs, baseline_sources=sources,
                             test=read_predictions(submission, inputs[42].sample_ids), fallback=True))
    return archives


def select(args, inputs):
    fallback = legacy(inputs)
    if args.manifest is None:
        return fallback
    entries = json.loads(args.manifest.read_text())
    eligible = []
    for entry in entries:
        paired = [audited_run(Path(entry[f"seed{seed}"]), inputs[seed], seed) for seed in SEEDS]
        left, right = (record[2] for record in paired)
        if left["method"] != right["method"] or left["columns"] != right["columns"]:
            raise ValueError(f'{entry["name"]}: stack configuration differs between splits')
        if not all(record[1]["passes"] and
                   (record[2].get("marginal_member") or {"passes": True})["passes"] for record in paired):
            continue
        rank = (min(record[1]["oof_auc"] for record in paired), paired[0][1]["oof_auc"], -len(left["members"]))
        eligible.append((rank, entry, paired))
    best = sorted(eligible, key=lambda item: item[0], reverse=True)
    if not best:
        return fallback
    first = best[0]
    second = next((entry for entry in best if entry is not first and entry[2][0][2]["method"] == "simple"), None)
    output = []
    for _, entry, paired in (item for item in (first, second) if item is not None):
        metrics = paired[0][2]
        test, comparison, missing = stack_test(metrics, inputs[42], entry.get("full_models", {}), args.budget_limited)
        output.append(dict(name=entry["name"], results=[record[:2] for record in paired],
                           test=test, weights=dict(zip(metrics["columns"], metrics["test_settings"]["weights"], strict=True)),
                           full_train_comparisons=comparison, budget_omissions=missing, fallback=False))
    if len(output) == 1:
        output.append(fallback[0])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="JSON list of named validated runs and full model directories")
    parser.add_argument("--audit", type=Path, default=ROOT / "logs/leak_audit.md")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--fold-dir", type=Path, default=ROOT / "artifacts/folds")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--note", type=Path, default=ROOT / "logs/final.md")
    parser.add_argument("--budget-limited", action="store_true")
    parser.add_argument("--provisional", action="store_true", help="Export audited archival fallbacks while trials run")
    args = parser.parse_args()
    if args.provisional and args.manifest:
        parser.error("Provisional export uses the audited archive")
    audit_sha256 = audit_gate(args.audit)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    inputs = {seed: load_inputs(args.data_dir, args.fold_dir / f"stratified5_seed{seed}.csv") for seed in SEEDS}
    if len(inputs[42].sample_ids) != 299_867:
        raise ValueError("Expected all 299,867 competition test IDs")
    candidates = select(args, inputs)
    lines = ["# S6E12 final adayları", ""]
    if args.provisional:
        lines += ["Durum: Yedek dosyalar ön doğrulamadan geçti. Yeni deneyler sürüyor.", ""]
    for index, candidate in enumerate(candidates, start=1):
        scores, test = candidate.pop("results"), candidate.pop("test")
        destination = args.output_dir / f"candidate{index}"
        metrics = {f"seed{seed}": record[1] for seed, record in zip(SEEDS, scores, strict=True)}
        write_run(destination, inputs[42], scores[0][0], test, dict(
            candidate, **metrics, independent_audit_sha256=audit_sha256,
            versions=package_versions("numpy", "pandas", "scipy", "scikit-learn"),
        ))
        saved = json.loads((destination / "metrics.json").read_text())
        lines += [
            f"## Aday {index} — {candidate['name']}", "",
            f"Seed 42 OOF **{metrics['seed42']['oof_auc']:.9f}**, seed 7 OOF **{metrics['seed7']['oof_auc']:.9f}**.",
            "Arşivdeki kontrol adayı." if candidate["fallback"] else
            ("İki bölünmedeki en düşük OOF AUC’ye göre seçildi." if index == 1 else
             "Dört üyeye kadar izin veren GenTF ağırlıklı sıra karışımı."),
            "", "Ağırlıklar", "",
            *[f"- {name} {weight:.6f}" for name, weight in candidate["weights"].items()],
            "", f"CSV SHA-256 `{saved['output_sha256']['submission.csv']}`.",
            f"Yerel dosya `{destination / 'submission.csv'}`.", "",
        ]
        for name, check in candidate.get("full_train_comparisons", {}).items():
            lines.append(f"- {name} tam eğitim ve kat ortalaması Spearman **{check['spearman']:.6f}**.")
            if check["investigate"]:
                lines.append(f"  Üst %10 örtüşmesi **{check['top_decile_overlap']:.4f}**. "
                             f"Olasılık yüzdelikleri {check['before_quantiles']} ve {check['after_quantiles']}.")
        if omitted := candidate.get("budget_omissions"):
            lines.append(f"Kota nedeniyle kat ortalaması kullanılan üyeler {', '.join(omitted)}.")
        lines.append("")
    lines.append("Kaggle yüklemesi ve seçim ayrı bir kullanıcı talebiyle yapılır.")
    atomic_write(args.note, lambda stream: stream.write("\n".join(lines) + "\n"), mode="w")
    write_json(args.output_dir / "selection.json", dict(
        audit_sha256=audit_sha256, provisional=args.provisional, candidates=candidates,
    ))


if __name__ == "__main__":
    main()
