"""Small CPU checks for the decoder, worst-pair objective and paired controls."""

import math
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from c2rpp.bank import decode, query_estimation_error, stage_targets, update_class
from c2rpp.method import DEFAULTS, NegativeQueue, _companions, _crl, _generator, _model, distill
from c2rpp.seeds import derive_seed


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3 * 8 * 8, 3)

    def forward_with_features(self, x):
        features = x.flatten(1)
        return self.layer(features), features

    def forward(self, x):
        return self.forward_with_features(x)[0]


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        rng_state = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng_state)
        torch.manual_seed(123)

    def test_quadrants_stay_in_parent_order_and_normalize_once(self):
        canvases = torch.empty(2, 3, 4, 4)
        for parent in range(2):
            for quadrant in range(4):
                row, col = divmod(quadrant, 2)
                canvases[parent, :, 2*row:2*row+2, 2*col:2*col+2] = (4*parent + quadrant) / 8
        views = decode(canvases, (0.25,) * 3, (0.5,) * 3)
        expected = ((torch.arange(8) / 8 - 0.25) / 0.5).view(-1, 1, 1, 1).expand_as(views)
        torch.testing.assert_close(views, expected)

    def test_streamed_rrm_and_absolute_updates_equal_dense_autograd(self):
        bank = [TinyClassifier().eval().requires_grad_(False) for _ in range(4)]
        base = 0.1 + 0.8 * torch.rand(2, 3, 8, 8)
        labels = torch.zeros(8, dtype=torch.long)
        cfg = {**DEFAULTS, "mean": (0.2,) * 3, "std": (0.4,) * 3}
        with torch.no_grad():
            decoded = decode(base, cfg["mean"], cfg["std"])
            current = torch.stack([F.cross_entropy(m(decoded), labels) for m in bank])
        # Force the maximizing pair to be two students, independent of the reference.
        real = current - torch.tensor([0.1, -1.0, 0.9, 0.2])
        expected_indices = {"relative": [1, 2], "absolute": [1], "anchor-only": [],
                            "reference-pairs": [0, 1], "mean-pairs": []}
        for matching, expected in expected_indices.items():
            with self.subTest(matching=matching):
                cfg["matching"] = matching
                ours = nn.Parameter(torch.zeros_like(base))
                dense = nn.Parameter(torch.zeros_like(base))
                ours_sgd = torch.optim.SGD([ours], lr=0.3)
                dense_sgd = torch.optim.SGD([dense], lr=0.3)
                _, term, indices = update_class(bank, real, base, ours, ours_sgd, 0, cfg)
                x = decode((base + dense).clamp(0, 1), cfg["mean"], cfg["std"])
                losses = torch.stack([F.cross_entropy(model(x), labels) for model in bank])
                errors = losses - real
                squared_pairs = torch.stack([(errors[i] - errors[j]).square()
                                             for i in range(len(bank)) for j in range(i + 1, len(bank))])
                penalty = {"relative": squared_pairs.max(), "absolute": errors.square().max(),
                           "reference-pairs": (errors[1:] - errors[0]).square().max(),
                           "mean-pairs": squared_pairs.mean(), "anchor-only": losses.new_zeros(())}[matching]
                (penalty + cfg["anchor_weight"] * losses[0]).backward()
                dense_sgd.step()
                self.assertEqual(indices, expected)
                self.assertAlmostEqual(term, penalty.item(), places=5)
                torch.testing.assert_close(ours, dense, atol=1e-7, rtol=1e-5)
                self.assertTrue(all(p.grad is None for m in bank for p in m.parameters()))

    def test_ls_pgd_reuse_and_pixel_bounds(self):
        model = TinyClassifier().eval()
        x = torch.rand(4, 3, 8, 8)
        y = torch.tensor([0, 1, 2, 0])
        cached = torch.full_like(x, 0.005)
        cfg = {**DEFAULTS, "mean": (0.0,) * 3, "std": (1.0,) * 3, "attack_steps": 2}
        old_loss = torch.tensor([0.0, float("inf"), 0.0, float("inf")])
        delta, _, scores = _companions(model, x, y, cached, old_loss, cfg)
        adjusted = (x + cached).clamp(0, 1) - x
        torch.testing.assert_close(delta[[0, 2]], adjusted[[0, 2]])
        self.assertTrue(delta.abs().max() <= cfg["attack_epsilon"] + 1e-6)
        self.assertTrue(((x + delta >= -1e-6) & (x + delta <= 1 + 1e-6)).all())
        with torch.no_grad():
            logits = model(x + delta)
            rival = logits.masked_fill(F.one_hot(y, 3).bool(), -torch.inf).amax(1)
            torch.testing.assert_close(scores, (1 - logits[torch.arange(4), y] + rival).clamp_min(0))

    def test_crl_uses_top_k_from_current_batch_and_queue(self):
        cfg = {**DEFAULTS, "queue_capacity": 2, "projection_dim": 2}
        queue = NegativeQueue(64, cfg, torch.device("cpu"))
        # Distinct classes and equal similarities give log(1 positive + 32 negatives).
        loss = _crl(torch.ones(128, 2), torch.arange(64), queue, cfg["temperature"])
        self.assertAlmostEqual(loss.item(), math.log(33), places=4)
        # Only the queue can supply negatives in this single-class batch.
        loss = _crl(torch.ones(2, 2), torch.tensor([0]), queue, cfg["temperature"])
        self.assertAlmostEqual(loss.item(), math.log(33), places=4)

    def test_stage_random_streams_are_distinct_across_runs(self):
        def draws(run, stage):
            model = _model(TinyClassifier, derive_seed(run, "stage-student-init", stage), torch.device("cpu"))
            order = torch.randperm(64, generator=_generator(run, "stage-student-shuffle", stage))
            queries = torch.randint(500, (32,), generator=_generator(run, "real-queries", stage))
            return tuple(model.layer.weight[0].detach().tolist()), tuple(order.tolist()), tuple(queries.tolist())

        records = [draws(run, stage) for run in range(3) for stage in range(3)]
        for stream in zip(*records):
            self.assertEqual(len(set(stream)), 9)
        self.assertEqual(records[1], draws(0, 1))

    def test_query_estimate_uses_actual_q_and_disjoint_remaining_examples(self):
        classes = [torch.arange(8), torch.arange(10, 18)]
        sources = [torch.tensor([2, 5]), torch.tensor([12, 16])]
        queries = [torch.tensor([0, 1, 1, 0]), torch.tensor([10, 10, 10, 10])]
        query_losses = [torch.tensor([[0., 0., 0., 0.], [0., 4., 4., 0.]]),
                        torch.tensor([[0., 0., 0., 0.], [5., 5., 5., 5.]])]

        def heldout_losses(models, images, ids, label, cfg, device):
            gap = torch.tensor([1., 3., 1., 3.]) if label == 0 else torch.full((len(ids),), 7.)
            return torch.stack((torch.zeros_like(gap), gap))

        with patch("c2rpp.bank._query_losses", side_effect=heldout_losses):
            rows, sampling = query_estimation_error([object(), object()], None, classes, sources,
                                                    queries, query_losses, {}, "cpu")
        self.assertEqual(sampling["heldout_ids"], [[3, 4, 6, 7], [11, 13, 14, 15, 17]])
        self.assertEqual([row["queries"] for row in rows], [4])
        self.assertEqual(rows[0]["per_class_error"], [0, 2])
        self.assertEqual(rows[0]["mean_absolute_pair_gap_error"], 1)

    def test_relative_tie_returns_a_distinct_pair_and_zero_update(self):
        model = TinyClassifier().eval().requires_grad_(False)
        bank = [TinyClassifier().eval().requires_grad_(False) for _ in range(3)]
        for member in bank:
            member.load_state_dict(model.state_dict())
        base = 0.1 + 0.8 * torch.rand(1, 3, 8, 8)
        residual = nn.Parameter(torch.zeros_like(base))
        cfg = {**DEFAULTS, "mean": (0.2,) * 3, "std": (0.4,) * 3,
               "matching": "relative", "anchor_weight": 0.0}
        labels = torch.zeros(4, dtype=torch.long)
        with torch.no_grad():
            loss = F.cross_entropy(model(decode(base, cfg["mean"], cfg["std"])), labels)
        targets = torch.full((3,), loss.item() - 0.25)
        before = residual.detach().clone()
        anchor, term, pair = update_class(bank, targets, base, residual,
                                          torch.optim.SGD([residual], lr=0.3), 0, cfg)
        self.assertGreater(anchor, 0)
        self.assertEqual(term, 0)
        self.assertEqual(pair, [0, 1])
        torch.testing.assert_close(residual, before, rtol=0, atol=0)

    def test_zero_rrm_step_recovers_paired_c2r_and_diagnostics_are_passive(self):
        images = torch.rand(3 * 25, 3, 8, 8)
        labels = torch.arange(3).repeat_interleave(25)
        cfg = {"ipc": 1, "mean": (0.2,) * 3, "std": (0.4,) * 3, "seed": 41,
               "stages": 2, "cycles": 1, "student_epochs": 1, "batch_size": 6,
               "ccr_batch_size": 5, "queries": 8, "rrm_lr": 0,
               "queue_capacity": 3, "negatives": 2, "projection_dim": 2, "attack_steps": 1}
        reference = TinyClassifier()
        baseline = distill(images, labels, TinyClassifier, None, {**cfg, "method": "c2r"}, "cpu")
        paired = distill(images, labels, TinyClassifier, reference, cfg, "cpu")
        traced = distill(images, labels, TinyClassifier, reference, {**cfg, "diagnostics": True}, "cpu")
        torch.testing.assert_close(baseline["canvases"], paired["canvases"], rtol=0, atol=0)
        torch.testing.assert_close(paired["canvases"], traced["canvases"], rtol=0, atol=0)
        self.assertEqual(traced["diagnostics"]["query_estimation"][0]["queries"], 8)
        sampling = traced["diagnostics"]["query_sampling"]
        for c, heldout in enumerate(sampling["heldout_ids"]):
            first = set(sampling["stage_query_ids"][0][c])
            self.assertFalse(set(heldout) & first)
            self.assertFalse(set(heldout) & set(sampling["initialization_ids"][c]))

        # Confirm passivity when the query targets actually affect the canvas updates.
        cfg["rrm_lr"] = 0.01
        active = distill(images, labels, TinyClassifier, reference, cfg, "cpu")
        measured = distill(images, labels, TinyClassifier, reference, {**cfg, "diagnostics": True}, "cpu")
        torch.testing.assert_close(active["canvases"], measured["canvases"], rtol=0, atol=0)
        outcome = measured["diagnostics"]
        self.assertEqual([r["scan"] for r in outcome["first_stage_trajectory"]], [0, 1])
        self.assertEqual(outcome["historical_pairs"]["total"], 3)  # one pair per class in stage 1

    def test_bank_windows_kd_and_time_budget(self):
        images = torch.rand(3 * 8, 3, 8, 8)
        labels = torch.arange(3).repeat_interleave(8)
        cfg = {"ipc": 1, "mean": (0.2,) * 3, "std": (0.4,) * 3, "seed": 41,
               "stages": 3, "cycles": 1, "student_epochs": 1, "batch_size": 8,
               "ccr_batch_size": 5, "queries": 4, "queue_capacity": 2,
               "negatives": 2, "projection_dim": 2, "attack_steps": 1}
        reference = TinyClassifier()
        for mode, bank_sizes in (("latest", [2, 2, 2]), ("window", [2, 3, 3]), ("refreshed", [2, 3, 4])):
            observed = []
            def targets(models, *args):
                observed.append(len(models))
                return stage_targets(models, *args)
            with self.subTest(mode=mode), patch("c2rpp.method.stage_targets", targets):
                result = distill(images, labels, TinyClassifier, reference, {**cfg, "bank_mode": mode}, "cpu")
                self.assertEqual(observed, bank_sizes)
                self.assertEqual(result["completed_cycles"], 3)
        cfg["time_budget_seconds"] = 1e-7
        baseline = distill(images, labels, TinyClassifier, None, {**cfg, "method": "c2r"}, "cpu")
        kd = distill(images, labels, TinyClassifier, reference, {**cfg, "method": "c2r-kd"}, "cpu")
        self.assertEqual(kd["completed_cycles"], 1)
        self.assertEqual(kd["timing_seconds"]["student"], 0)
        self.assertEqual(kd["timing_seconds"]["rrm"], 0)
        self.assertFalse(torch.equal(kd["canvases"], baseline["canvases"]))
        self.assertTrue(all(p.grad is None for p in reference.parameters()))


if __name__ == "__main__":
    unittest.main()
