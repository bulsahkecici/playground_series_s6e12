"""Regression tests for isolated fitting and restartable GenTF scoring."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from experiment import Inputs, file_hash, id_hash, load_inputs, write_json, write_npz
from final_candidates import full_predictions
from gentf import MASK, Settings, run, training_plan
from stack import fit_hill, fit_logistic, strict_matrices


class IsolatedStackTest(unittest.TestCase):
    def test_outer_labels_do_not_change_fits_or_predictions(self):
        rng = np.random.default_rng(16)
        ids = np.arange(500)
        folds = np.repeat(np.arange(5), 100)
        y = np.tile(np.repeat([0, 1], 50), 5)
        inputs = Inputs(ids, y, folds, np.arange(500, 525), np.arange(500, 525),
                        {"train": "fixture"}, None, None)
        fit, cal, held = inputs.split(42, 2, calibration=True)
        flipped = y.copy()
        flipped[held] = 1 - flipped[held]
        changed = replace(inputs, y=flipped)
        for actual, expected in zip(changed.split(42, 2, calibration=True), (fit, cal, held), strict=True):
            np.testing.assert_array_equal(actual, expected)

        with TemporaryDirectory() as directory:
            members = []
            for name in ("gentf", "lightgbm"):
                base = Path(directory) / name
                output = base / "fold2"
                output.mkdir(parents=True)
                prediction = output / "predictions.npz"
                # Bank rows are deliberately reversed to exercise ID alignment.
                rows = np.r_[cal, held][::-1]
                values = ((rng.random(len(rows)) + y[rows]) / 2).clip(0.01, 0.99)
                write_npz(prediction, id=ids[rows], attrition=values, base_fit_id=ids[fit])
                write_json(output / "metrics.json", dict(
                    kind="calibration", input_sha256=inputs.hashes, fold_seed=42, fold=2,
                    output_sha256=file_hash(prediction), base_fit_id_sha256=id_hash(ids[fit]),
                    calibration_id_sha256=id_hash(ids[cal]), labeled_fit_y_sha256=id_hash(y[fit]),
                ))
                members.append(dict(name=name, calibration=str(base)))

            def predict(source):
                x, other, fitting, _, _ = strict_matrices(members, source, 42, 2)
                labels = source.y[fitting]
                return (
                    fit_logistic(x, labels, other, "logit", 4202, np.array([0, 1])),
                    fit_hill(x, labels, other, 4202, np.array([0.6, 0.4]), gentf_floor=0.5),
                )

            for (original, settings), (actual, latest) in zip(predict(inputs), predict(changed), strict=True):
                np.testing.assert_array_equal(original, actual)
                self.assertEqual(settings, latest)

            path = Path(members[0]["calibration"]) / "fold2/metrics.json"
            metrics = json.loads(path.read_text())
            metrics["labeled_fit_y_sha256"] = id_hash(flipped[held])
            write_json(path, metrics)
            with self.assertRaisesRegex(ValueError, "membership"):
                strict_matrices(members, inputs, 42, 2)


class GenTFTest(unittest.TestCase):
    def test_mask_excludes_outer_labels(self):
        ids = np.arange(100)
        y = np.tile([0, 1], 50)
        folds = np.repeat(np.arange(5), 20)
        inputs = Inputs(ids, y, folds, np.arange(100, 114), np.arange(100, 114), {}, None, None)
        fit, _, held = inputs.split(42, 0)
        flipped = y.copy()
        flipped[held] = 1 - flipped[held]
        rows, labels = training_plan(inputs, fit, True)
        _, changed_labels = training_plan(replace(inputs, y=flipped), fit, True)
        np.testing.assert_array_equal(labels, changed_labels)
        self.assertEqual(len(rows), 114)
        self.assertTrue(np.all(labels[np.r_[held, np.arange(100, 114)]] == MASK))
        np.testing.assert_array_equal(labels[fit], y[fit])

    def test_checkpoint_resume_and_field_sum(self):
        rng = np.random.default_rng(4)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = pd.DataFrame({f"column{i}": rng.integers(0, 3, 80) for i in range(27)})
            train["attrition"] = np.tile(["No", "Yes"], 40)
            train.insert(0, "id", np.arange(80))
            test = train.drop(columns="attrition").iloc[:20].copy()
            test["id"] = np.arange(80, 100)
            train.to_csv(root / "train.csv", index=False)
            test.to_csv(root / "test.csv", index=False)
            sample = test[["id"]].iloc[::-1].assign(attrition=0.5)
            sample.to_csv(root / "sample_submission.csv", index=False)
            folds = train[["id"]].assign(fold=np.repeat(np.arange(5), 16))
            folds.to_csv(root / "folds.csv", index=False)
            settings = Settings(epochs=2, width=8, layers=1, heads=2, training_batch=16,
                                scoring_batch=16, validation_orders=2, test_orders=1)
            args = SimpleNamespace(device="cpu", threads=1, data_dir=root, folds=root / "folds.csv",
                                   seed=42, fold=0, model_seed=21, kind="fold", semi=True,
                                   stop_after_epoch=1, output_dir=root / "resumed")
            self.assertEqual(run(args, settings)["epochs_completed"], 1)
            args.stop_after_epoch = None
            resumed = run(args, settings)
            args.output_dir = root / "continuous"
            direct = run(args, settings)
            self.assertEqual(resumed["train_loss_by_epoch"], direct["train_loss_by_epoch"])
            for name in ("oof.npz", "test.npz"):
                with np.load(root / "resumed" / name) as found, np.load(root / "continuous" / name) as expected:
                    np.testing.assert_array_equal(found["log_odds"], expected["log_odds"])
                    np.testing.assert_array_equal(found["field_llr"], expected["field_llr"])
                    np.testing.assert_allclose(found["field_llr"].sum(1) + resumed["log_prior"],
                                               found["log_odds"], atol=5e-5, rtol=0)
                    if name == "test.npz":
                        np.testing.assert_array_equal(found["id"], sample.id)

            full_directories = []
            full_logits = []
            args.fold, args.kind = None, "full"
            for model_seed in (21, 22):
                args.model_seed = model_seed
                args.output_dir = root / f"full{model_seed}"
                full = run(args, settings)
                self.assertEqual(full["fit_rows"], len(train))
                self.assertEqual(full["masked_rows"], len(test))
                self.assertEqual(set(full["files_sha256"]), {"test.npz"})
                full_directories.append(args.output_dir)
                with np.load(args.output_dir / "test.npz") as saved:
                    full_logits.append(saved["log_odds"])
            inputs = load_inputs(root, args.folds)
            scores, reports = full_predictions(full_directories, "gentf", "attrition", inputs)
            np.testing.assert_allclose(scores, expit(np.mean(full_logits, axis=0)), atol=1e-12, rtol=0)
            self.assertEqual(len(reports), 2)


if __name__ == "__main__":
    unittest.main()
