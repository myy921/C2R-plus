import unittest
from argparse import Namespace
from pathlib import Path

import torch

from c2rpp.diagnostics import LinearCKA, classwise_tau_b
from c2rpp.study import jobs


def plan(suite):
    args = Namespace(suite=suite, dataset=None, ipc=None, seed=None, runs=Path("runs"),
                     data_root=Path("data"), config=None, threads=None, workers=0,
                     device="cpu", download=False, full_data_control=False, heldout=None)
    return list(jobs(args))


class FinalStudyTests(unittest.TestCase):
    def test_gallery_names_separate_full_and_learner_only_methods(self):
        for suite, expected in (("gallery", "c2rpp"), ("gallery-learner-only", "learner-only")):
            methods = {cmd[cmd.index("--method") + 1] if "--method" in cmd else "c2rpp"
                       for cmd, _, _ in plan(suite) if cmd[0] == "distill"}
            self.assertEqual(methods, {expected})

    def test_sensitivity_schedules_actual_full_method_lambda_and_query_runs(self):
        distillations = [(out.parent.name, cmd) for cmd, out, _ in plan("sensitivity") if cmd[0] == "distill"]
        names = {name for name, _ in distillations}
        self.assertTrue({"lambda-0", "lambda-0.03", "sensitivity-default", "lambda-0.3",
                         "queries-8", "queries-16"} <= names)
        for name, cmd in distillations:
            if name in {"lambda-0", "lambda-0.03", "sensitivity-default", "lambda-0.3",
                        "queries-8", "queries-16"}:
                self.assertNotIn("learner-only", cmd)
                self.assertIn("--diagnostics", cmd)

    def test_five_distillation_seeds_share_one_reference_per_dataset(self):
        for suite, expected in (("lowres", 3), ("highres", 6), ("stronger-attacks", 3)):
            runs = plan(suite)
            references = {out for cmd, out, _ in runs if cmd[0] == "reference"}
            self.assertEqual(len(references), expected)
            seeds = set()
            for cmd, _, inputs in runs:
                if cmd[0] == "distill":
                    seeds.add(cmd[cmd.index("--seed") + 1])
                    if inputs:
                        self.assertTrue(set(inputs) <= references)
            self.assertEqual(seeds, set("01234"))

    def test_transfer_reuses_convnet_canvases_for_all_five_students(self):
        runs = plan("transfer")
        transfers = {}
        for cmd, _, inputs in runs:
            if cmd[0] == "evaluate":
                self.assertEqual(cmd[cmd.index("--arch") + 1], "convnet")
                transfers.setdefault(inputs[0], set()).add(cmd[cmd.index("--student-arch") + 1])
        self.assertTrue(transfers)
        for architectures in transfers.values():
            self.assertEqual(architectures, {"convnet", "resnet18", "alexnet", "vgg11", "vit-tiny"})

    def test_analysis_has_a_diagnostic_for_each_trained_evaluation_student(self):
        runs = plan("analysis")
        students = {out.with_name(f"{out.stem}.student-{i}.pt")
                    for cmd, out, _ in runs if cmd[0] == "evaluate" for i in (0, 1)}
        measured = {inputs[1] for cmd, _, inputs in runs if cmd[0] == "diagnose"}
        self.assertEqual(len(students), 20)  # Two arms, two students, five distillations.
        self.assertEqual(students, measured)

    def test_streaming_cka_matches_centered_gram_matrices(self):
        g = torch.Generator().manual_seed(17)
        x = torch.randn(13, 6, generator=g, dtype=torch.double)
        y = torch.randn(13, 3, generator=g, dtype=torch.double)
        score = LinearCKA()
        score.update(x[:5], y[:5])
        score.update(x[5:], y[5:])
        x, y = x - x.mean(0), y - y.mean(0)
        xx, yy = x @ x.T, y @ y.T
        self.assertAlmostEqual(score.value(), float((xx * yy).sum() / (xx.norm() * yy.norm())), places=12)

    def test_tau_b_handles_tied_learners_and_constant_classes(self):
        x = torch.tensor([[1, 1], [1, 1], [2, 1]])
        y = torch.tensor([[1, 1], [2, 1], [3, 1]])
        score = classwise_tau_b(x, y)
        self.assertAlmostEqual(score["mean_tau_b"], 2 / 6**.5)
        self.assertEqual(score["class_tau_b"][1], None)
        self.assertEqual(score["defined_classes"], 1)


if __name__ == "__main__":
    unittest.main()
