"""Table IV reuses the Table II metric and treats a distillation run as the unit."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from statistics import stdev
from unittest.mock import patch

import torch
from torch import nn

from c2rpp.attacks import attack_cases, build_attack
from c2rpp.data import SUBSETS
from c2rpp.statistics import LOW_RES, RADII, attack_metrics, load_runs, signed_rank, table_iv


class TableIVTests(unittest.TestCase):
    def test_zero_and_tied_magnitudes_in_signed_rank(self):
        result = signed_rank([0, 1, 2, -2, 3, 4])
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["negative_rank_sum"], 2.5)
        self.assertEqual(result["p_two_sided"], 8 / 2**5)
        self.assertEqual(result["p_greater"], 4 / 2**5)

    def test_attack_keys_and_success_across_five_restarts(self):
        cfg = {"attacks": ["autoattack", "pgd100x5", "square"], "aa_radii": [2]}
        cases = {case.key: case for case in attack_cases(cfg)}
        self.assertEqual(set(cases), {"a3@2/255", "pgd100x5@2/255", "square@2/255"})
        model = nn.Flatten()
        images = torch.tensor([[[[0.0, 1.0]]], [[[0.0, 1.0]]]])
        labels = torch.ones(2, dtype=torch.long)
        batch_sizes = []

        def restart(net, x, y, **kwargs):
            self.assertEqual(kwargs["steps"], 100)
            self.assertAlmostEqual(kwargs["eps"], 2/255)
            batch_sizes.append(len(y))
            trial = x.clone()
            if len(batch_sizes) == 1:
                trial[0] = x[0].flip(-1)
            return trial

        with patch("c2rpp.attacks.linf_attack", side_effect=restart):
            trial = build_attack(cases["pgd100x5@2/255"], model, cfg, "cpu")(images, labels, 0)
        self.assertEqual(batch_sizes, [2, 1, 1, 1, 1])
        self.assertEqual(model(trial).argmax(1).tolist(), [0, 1])

    def test_interval_and_median_sd_use_five_runs_not_ten_students(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for dataset in (*LOW_RES, *SUBSETS):
                ipcs = (1, 5, 10, 30, 50) if dataset in LOW_RES else (1, 10, 50)
                for ipc in ipcs:
                    for seed in range(5):
                        for method in ("c2r", "c2rpp"):
                            # Average 2 students -> 12+seed or 12+2*seed.
                            base = 10 + (1 if method == "c2r" else 2) * seed
                            students = []
                            for sid, value in ((2 * seed, base), (2 * seed + 1, base + 4)):
                                attacks = {m: value for r in RADII for m in attack_metrics(r)}
                                if dataset in LOW_RES:
                                    attacks["a3@2/255"] = value
                                students.append(dict(eval_seed=sid, samples=100, clean=value, attacks=attacks))
                            record = dict(kind="evaluation", architecture="convnet", config={},
                                          dataset=dataset, seed=seed, artifact_sha256=f"{seed}-{method}",
                                          data_splits={"test": {"samples": 100}},
                                          distillation=dict(ipc=ipc, seed=seed, method=method,
                                                            matching="relative", bank_mode="refreshed"),
                                          students=students)
                            stem = f"{dataset}-{ipc}-{seed}-{method}"
                            (root/f"main-{stem}.json").write_text(json.dumps(record))
                            if dataset in LOW_RES and ipc in (10, 50):
                                for student in students:
                                    student["attacks"] = {"pgd100x5@2/255": 7, "square@2/255": 8,
                                                          "a3@2/255": 99}
                                (root/f"extra-{stem}.json").write_text(json.dumps(record))
            (root/"main-smoke.json").write_text(json.dumps(dict(kind="evaluation", architecture="convnet",
                                                  dataset="smoke", distillation={"method":"c2r"})))
            runs = load_runs(root.glob("main-*.json"))
            stronger = load_runs(root.glob("extra-*.json"), stronger=True)
            result = table_iv(runs, "all", stronger)
            self.assertEqual(len(result["attack_accuracy"]), 36)
            for row in result["attack_accuracy"]:
                expected = {"AutoAttack": 14 if row["method"] == "c2r" else 16,
                            "PGD-100x5": 7, "Square": 8}
                self.assertEqual(row["accuracy_pct"], expected[row["attack"]])
            self.assertEqual(len(result["paired_gains"]), 6)
            self.assertEqual(len(result["median_sds"]), 32)
            for row in result["paired_gains"]:
                self.assertEqual(row["mean_gain_pp"], 2)
                self.assertAlmostEqual(row["ci95_low_pp"], 2 - 2.7764451051978 / math.sqrt(2))
            for row in result["median_sds"]:
                self.assertAlmostEqual(row["median_sd_pp"], stdev(range(5)) * (1 if row["method"] == "c2r" else 2))
            ranks = table_iv(runs, "ranks")
            for name, n in (("table_I", 15), ("table_III", 18)):
                self.assertEqual(ranks[name]["wins"], n)
                self.assertEqual(ranks[name]["p_two_sided"], 2 / 2**n)
            del runs["cifar10", 10, "c2r"][4]
            with self.assertRaisesRegex(ValueError, "five matching distillation seeds"):
                table_iv(runs, "b")


if __name__ == "__main__":
    unittest.main()
