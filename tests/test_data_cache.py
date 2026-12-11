"""Data-loading and resume checks using small, offline image folders."""

import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from c2rpp import cli, study
from c2rpp.data import DataSplits, IMAGENETTE_V2_SIZES, SUBSETS, _CIFAR10Split, build_split


def images(root, split, count):
    for label, wnid in enumerate(SUBSETS["imagenette"]):
        folder = root / split / wnid
        folder.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            Image.new("RGB", (8, 8), (label, idx, 64)).save(folder / f"{idx}.png")


class SmallNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.head = nn.Linear(3, classes)

    def forward_with_features(self, x):
        features = x.mean(dim=(2, 3))
        return self.head(features), features

    def forward(self, x):
        return self.forward_with_features(x)[0]


class SplitTests(unittest.TestCase):
    def test_imagenette_public_studies_use_separate_trees(self):
        def inspect_job(job, data):
            split = "test" if job.command == "evaluate" else "train"
            dataset = data.get(split)
            self.assertEqual(dataset.split_root.parent.name, expected_dir)
            self.assertEqual(tuple(dataset.classes), SUBSETS["imagenette"])
            if expected_dir == "imagenette2":
                self.assertEqual(data.fingerprints((split,))[split]["source"], "imagenette-v2")
            job.output.parent.mkdir(parents=True, exist_ok=True)
            job.output.write_text("fixture")

        with tempfile.TemporaryDirectory() as tmp, patch.dict(IMAGENETTE_V2_SIZES, train=30, test=20):
            root = Path(tmp)
            for directory, ntrain, nval in [("imagenette2", 3, 2), ("imagenet", 2, 1)]:
                images(root / directory, "train", ntrain)
                images(root / directory, "val", nval)
            for suite, expected_dir in [("generalization", "imagenette2"), ("highres", "imagenet")]:
                with self.subTest(suite=suite), patch.object(study, "run", side_effect=inspect_job) as run:
                    study.main([suite, "--dataset", "imagenette", "--ipc", "10", "--seed", "0",
                                "--data-root", str(root), "--runs", str(root / suite), "--execute"])
                    self.assertTrue(any(call.args[0].command == "evaluate" for call in run.call_args_list))

    def test_imagenette_v2_rejects_wrong_tree_and_incomplete_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images(root / "imagenet", "val", 1)
            with self.assertRaises(FileNotFoundError):
                build_split("imagenette", root, "test", protocol="guard")
            images(root / "imagenette2-160", "val", 1)
            with self.assertRaisesRegex(ValueError, "3,925"):
                build_split("imagenette", root, "test", protocol="guard")
            with self.assertRaisesRegex(ValueError, "ConvNet"):
                build_split("imagenette", root / "imagenette2-160", "test")

    def test_v2_evaluation_of_legacy_canvases_requires_matching_train_content(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(IMAGENETTE_V2_SIZES, train=20, test=10):
            tree = Path(tmp) / "imagenette2"
            images(tree, "train", 2)
            images(tree, "val", 1)
            data = DataSplits("imagenette", tree, protocol="guard")
            splits = data.fingerprints(("train", "test"))
            legacy = {k: v for k, v in splits["train"].items() if k != "source"}
            def resolve(train):
                return cli.canvas_training_split({"data_splits": {"train": train}}, data, splits["test"])
            self.assertEqual(resolve(legacy), splits["train"])
            with self.assertRaisesRegex(ValueError, "training split"):
                resolve(dict(legacy, sha256="different"))
            with self.assertRaisesRegex(ValueError, "training split"):
                resolve(None)
            with patch.object(data, "fingerprints", side_effect=AssertionError("train split reopened")):
                self.assertEqual(resolve(splits["train"]), splits["train"])

    def test_train_only_distillation_and_test_only_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_root, test_root = root / "original", root / "evaluation"
            images(train_root, "train", 4)
            images(test_root, "val", 1)
            cfg = root / "config.json"
            cfg.write_text(json.dumps({"cycles": 1, "stages": 1, "attack_steps": 1,
                                       "eval_epochs": 1, "ccr_batch_size": 8, "batch_size": 8}))
            common = ["--dataset", "imagenette", "--device", "cpu", "--threads", "1", "--config", str(cfg)]
            canvas = root / "canvases.pt"
            result = root / "evaluation.json"
            with patch.object(cli, "make_model", side_effect=lambda arch, n, size: SmallNet(n)):
                cli.main(["distill", *common, "--method", "c2r", "--ipc", "1", "--data-root",
                          str(train_root), "--output", str(canvas)])
                evaluate = ["evaluate", *common, "--artifact", str(canvas), "--data-root",
                            str(test_root), "--students", "1", "--attacks", "clean", "--output", str(result)]
                with self.assertRaisesRegex(ValueError, "expected 500 evaluation images, found 10"):
                    cli.main(evaluate)
                images(test_root, "val", 50)
                cli.main(evaluate)
            metadata = torch.load(canvas, weights_only=True)
            evaluated = json.loads(result.read_text())
            self.assertEqual(evaluated["data_splits"]["train"], metadata["data_splits"]["train"])
            self.assertEqual(evaluated["data_splits"]["test"]["samples"], 500)
            self.assertEqual(set(metadata["data_splits"]), {"train"})
            self.assertNotIn("bank_mode", metadata["config"])
            self.assertNotIn("matching", metadata["config"])
            self.assertNotIn("rrm_lr", metadata["config"])

    def test_cifar_preserves_checksums_with_only_requested_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / _CIFAR10Split.base_folder
            folder.mkdir()
            data = pickle.dumps({"data": np.zeros((1, 3072), dtype=np.uint8), "labels": [0]})
            meta = pickle.dumps({"label_names": ["a"]})
            (folder / "train-fixture").write_bytes(data)
            (folder / "meta-fixture").write_bytes(meta)
            files = [["train-fixture", hashlib.md5(data).hexdigest()]]
            metadata = {"filename": "meta-fixture", "md5": hashlib.md5(meta).hexdigest(), "key": "label_names"}
            with patch.object(_CIFAR10Split, "train_list", files), patch.object(_CIFAR10Split, "meta", metadata):
                self.assertEqual(len(build_split("cifar10", tmp, "train")), 1)
                (folder / "train-fixture").write_bytes(b"corrupt")
                with self.assertRaisesRegex(RuntimeError, "corrupted"):
                    build_split("cifar10", tmp, "train")

    def test_native_tiny_validation_does_not_need_a_train_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val = root / "tiny-imagenet-200" / "val"
            (val / "images").mkdir(parents=True)
            classes = [f"n{i:08d}" for i in range(200)]
            annotations = []
            tile = Image.new("RGB", (2, 2), "blue")
            for i in reversed(range(200)):
                name = f"{i}.png"
                tile.save(val / "images" / name)
                annotations.append(f"{name}\t{classes[i]}\t0\t0\t1\t1")
            (val / "val_annotations.txt").write_text("\n".join(annotations))
            test = build_split("tinyimagenet", root, "test")
            self.assertEqual(list(test.classes), classes)
            self.assertEqual(len(test), 200)
            image, index = test[0]
            self.assertEqual(index, 199)
            self.assertEqual(tuple(image.shape), (3, 64, 64))

    def test_same_path_different_contents_and_sample_counts_change_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images(root, "train", 1)
            images(root, "val", 1)
            def snapshot():
                return DataSplits("imagenette", root).fingerprints(("train", "test"))
            original = snapshot()
            file = root / "val" / SUBSETS["imagenette"][0] / "0.png"
            Image.new("RGB", (8, 8), "red").save(file)
            changed = snapshot()
            self.assertEqual(original["train"], changed["train"])
            self.assertNotEqual(original["test"]["sha256"], changed["test"]["sha256"])
            images(root, "val", 2)
            expanded = snapshot()
            self.assertEqual(expanded["test"]["samples"], 20)
            self.assertNotEqual(changed["test"]["sha256"], expanded["test"]["sha256"])

    def test_study_reuses_download_flag_but_rejects_changed_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images(root, "train", 1)
            images(root, "val", 1)
            args = ["drop-rate", "--dataset", "imagenette", "--ipc", "1", "--seed", "0",
                    "--data-root", str(root), "--runs", str(root / "runs"), "--execute"]
            def minimal_job(job, data):
                job.output.parent.mkdir(parents=True, exist_ok=True)
                job.output.write_text("test fixture")
            with patch.object(study, "run", side_effect=minimal_job) as launch:
                study.main(args + ["--download"])
                calls = launch.call_count
                self.assertGreater(calls, 0)
                study.main(args)
                self.assertEqual(launch.call_count, calls)
                images(root, "val", 2)
                with self.assertRaisesRegex(ValueError, "different provenance"):
                    study.main(args)
                self.assertEqual(launch.call_count, calls)


if __name__ == "__main__":
    unittest.main()
