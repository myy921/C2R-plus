"""Regression checks for manuscript evaluation grids and multi-seed reports."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn

from c2rpp.attacks import attack_cases, build_attack
from c2rpp.evaluation import evaluate
from c2rpp.report import main as report_cli, summarize


class ProtocolTests(unittest.TestCase):
    def test_default_attack_grids(self):
        standard = {f"{name}@{r}/255" for name in ("fgsm", "pgd", "cw", "vmi", "jitter")
                    for r in (2, 4, 8)}
        aa = {f"a3@{r}/255" for r in (1, 2, 3, 4)}
        for size, expected in ((32, standard | aa), (64, standard | aa), (128, standard)):
            with self.subTest(size=size):
                cases = attack_cases({"image_size": size, "protocol": "convnet"})
                self.assertEqual({c.key for c in cases}, expected)
                self.assertEqual(len(cases), len(expected))
        cfg = {"protocol": "guard"}
        cases = {c.key: c for c in attack_cases(cfg)}
        self.assertEqual(set(cases), {"pgd@1/255", "square@1/255", "guard-autoattack@1/255",
                                      "cw@c=1e-05", "mim@1/255"})
        self.assertIsNone(cases["cw@c=1e-05"].radius)
        with patch("c2rpp.attacks.linf_attack") as attack:
            model = nn.Identity()
            x, y = torch.zeros(1, 3, 1, 1), torch.zeros(1, dtype=torch.long)
            build_attack(cases["pgd@1/255"], model, cfg, "cpu")(x, y, 0)
            self.assertEqual(attack.call_args.kwargs["steps"], 100)
            self.assertEqual(attack.call_args.kwargs["eps"], 1 / 255)

    def test_pixel_space_clean_and_optional_fgsm(self):
        class Threshold(nn.Module):
            def forward(self, x):
                score = x[:, 0, 0, 0]
                return torch.stack([-score, score], dim=1)

        model = Threshold()
        pixels = torch.tensor([0.25, 0.501, 0.75]).view(3, 1, 1, 1)
        loader = [(pixels.expand(-1, 3, -1, -1), torch.tensor([0, 1, 1]))]
        cfg = {"mean": (0.5,) * 3, "std": (0.25,) * 3, "attacks": []}
        clean = evaluate(model, loader, cfg, "cpu")
        self.assertEqual(clean, {"clean": 100.0, "pgd_drop_rate": None, "samples": 3, "attacks": {}})
        attacked = evaluate(model, loader, {**cfg, "attacks": ["fgsm"], "radii": [2]}, "cpu")
        self.assertEqual(attacked["clean"], clean["clean"])
        self.assertAlmostEqual(attacked["attacks"]["fgsm@2/255"], 200 / 3)
        self.assertTrue(model.training)


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def record(self, relative_path, seed, observations, *, full_data=False):
        students = [{"eval_seed": i, "clean": clean, "attacks": attacks}
                    for i, clean, attacks in observations]
        payload = {"dataset": "cifar100", "architecture": "convnet", "seed": seed,
                   "kind": "evaluation", "config": {"seed": seed}, "students": students}
        if not full_data:
            payload.update(artifact_sha256=f"canvases-{seed}",
                           distillation={"method": "c2rpp", "seed": seed, "ipc": 1})
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_metrics_cli_combines_seeds_and_finds_nested_full_data(self):
        pgd = "pgd@2/255"
        self.record("seed0/evaluation.json", 0, [(1, 20, {pgd: 5}), (2, 60, {pgd: 15})])
        self.record("seed1/evaluation.json", 1, [(3, 70, {pgd: 40}), (4, 90, {pgd: 40})])
        self.record("dr/cifar100/full-data-pgd.json", 0, [(1, 80, {pgd: 60})], full_data=True)
        recipe = self.root / "dr/cifar100/full-data-pgd.recipe.json"
        recipe.write_text("{}", encoding="utf-8")
        output = self.root / "summary.csv"
        report_cli(["metrics", str(self.root), "--output", str(output)])
        with output.open(encoding="utf-8", newline="") as stream:
            rows = {(r["method"], r["metric"]): r for r in csv.DictReader(stream)}
        for metric, expected in (("clean", 60), (pgd, 25), ("DR@2/255", 100 * (1-25/60))):
            self.assertAlmostEqual(float(rows["c2rpp", metric]["value"]), expected)
            self.assertEqual(rows["c2rpp", metric]["distill_seeds"], "2")
        self.assertEqual(float(rows["full-data", "DR@2/255"]["value"]), 25.0)

    def test_derived_metrics_require_identical_seed_coverage(self):
        attacks = {f"{name}@2/255": 30 for name in ("fgsm", "pgd", "cw", "vmi", "jitter")}
        first = self.record("evaluation-0.json", 0, [(1, 50, attacks)])
        second = self.record("evaluation-1.json", 1, [(2, 75, {})])
        partial = {row["metric"] for row in summarize([first, second])}
        self.assertNotIn("DR@2/255", partial)
        self.assertNotIn("five-attack-mean@2/255", partial)
        self.assertIn("five-attack-mean@2/255", {r["metric"] for r in summarize([first])})

    def test_legacy_standard_scores_and_new_adaptive_scores_remain_separate(self):
        legacy = self.record("old.json", 1, [(11, 75, {"autoattack@2/255": 50})])
        current = self.record("new.json", 1, [(11, 75, {"a3@2/255": 25})])
        scores = {row["metric"]: row["value"] for row in summarize([legacy, current])}
        self.assertEqual(scores, {"clean": 75, "autoattack@2/255": 50, "a3@2/255": 25})

    def test_duplicates_are_compared_per_student(self):
        pgd = "pgd@2/255"
        obs = [(11, 50, {pgd: 25}), (12, 60, {pgd: 35})]
        first = self.record("evaluation-original.json", 1, obs)
        copy = self.record("evaluation-copy.json", 1, list(reversed(obs)))
        self.assertEqual(summarize([first]), summarize([first, copy]))
        differing = self.record("evaluation-conflict.json", 1, [(11, 50, {pgd: 24}), (12, 60, {pgd: 36})])
        with self.assertRaisesRegex(ValueError, "Conflicting observations"):
            summarize([first, differing])


if __name__ == "__main__":
    unittest.main()
