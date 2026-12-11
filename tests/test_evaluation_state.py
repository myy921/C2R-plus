"""Evaluation must preserve the caller's model and isolate each attack's RNG."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from c2rpp.evaluation import evaluate


class EvaluationStateTests(unittest.TestCase):
    def test_guard_autoattack_uses_the_same_standard_ensemble_as_guard(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(12, 200))
        images = torch.rand(2, 3, 2, 2)
        labels = torch.tensor([5, 10])
        implementation = Mock()
        implementation.AutoAttack.return_value.side_effect = lambda x, y: x
        cfg = dict(protocol="guard", mean=[0.5] * 3, std=[0.25] * 3, attacks=["autoattack"])
        with patch.dict("sys.modules", {"torchattacks": implementation}), patch("c2rpp.evaluation.adaptive_accuracy") as a3:
            result = evaluate(model, [(images, labels)], cfg, "cpu")
        a3.assert_not_called()
        self.assertEqual(set(result["attacks"]), {"guard-autoattack@1/255"})
        kwargs = implementation.AutoAttack.call_args.kwargs
        self.assertEqual((kwargs["norm"], kwargs["eps"], kwargs["version"]), ("Linf", 1 / 255, "standard"))
        self.assertNotIn("n_classes", kwargs)
        self.assertIsInstance(kwargs["seed"], int)

    def test_attack_streams_and_frozen_batch_norm(self):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(12, 2))
        model.train()
        model[0].eval().requires_grad_(False)
        batches = [(torch.ones(1, 3, 2, 2), torch.tensor([0]))] * 2
        cfg = {"mean": [0.5] * 3, "std": [0.25] * 3, "radii": [2], "seed": 7}

        def attack_streams(names):
            starts = {}

            def build(case, wrapper, config, device):
                def attack(images, labels, seed):
                    starts.setdefault(case.key, []).append(seed)
                    return images
                return attack

            with patch("c2rpp.evaluation.build_attack", side_effect=build):
                evaluate(model, batches, dict(cfg, attacks=names), "cpu")
            return starts

        torch_state = torch.get_rng_state().clone()
        starts = attack_streams(["pgd", "fgsm"])
        self.assertEqual(starts, attack_streams(["fgsm", "pgd"]))
        self.assertEqual(starts["pgd@2/255"], attack_streams(["pgd"])["pgd@2/255"])
        self.assertEqual(len(set(starts["pgd@2/255"] + starts["fgsm@2/255"])), 4)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertFalse(model[0].training)
        self.assertFalse(model[0].weight.requires_grad)
        self.assertTrue(model[-1].weight.requires_grad)
