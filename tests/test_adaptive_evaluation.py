"""Check the adaptive evaluator's accuracy and full-test-set reporting."""

import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from c2rpp.adaptive_evaluation import adaptive_accuracy
from c2rpp.evaluation import evaluate


class ThresholdClassifier(torch.nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.classes = classes

    def forward(self, images):
        margin = images[:, 0, 0, 0] - .5
        unused = margin.new_full((len(images), self.classes - 2), -2.)
        return torch.cat((-margin[:, None], margin[:, None], unused), dim=1)


class AdaptiveEvaluationTests(unittest.TestCase):
    def setUp(self):
        values = torch.tensor([.27, .46, .49, .51, .55, .74, .73, .22])
        self.pixels = values[:, None, None, None].expand(-1, 3, 2, 2).clone()
        self.labels = torch.tensor([0, 0, 1, 1, 1, 1, 0, 0])

    def test_known_robust_count_on_three_output_spaces(self):
        # Within +/- .08, only .27, .74 and .22 must keep the correct prediction.
        original = self.pixels.clone()
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        for dataset, classes in [('cifar10', 10), ('cifar100', 100), ('tinyimagenet', 200)]:
            with self.subTest(dataset=dataset):
                correct = adaptive_accuracy(ThresholdClassifier(classes), self.pixels, self.labels,
                                            dataset=dataset, eps=.08, seed=19, batch_size=8,
                                            device=torch.device('cpu'), budget=100)
                self.assertEqual(correct, 3)
                self.assertTrue(torch.equal(self.pixels, original))

    def test_uses_entire_split_once_per_radius(self):
        batches = DataLoader(TensorDataset(self.pixels, self.labels), batch_size=3)
        config = dict(protocol="convnet", dataset="cifar10", mean=[0.] * 3, std=[1.] * 3,
                      attacks=["autoattack"], aa_radii=[1, 3], seed=5)
        with patch("c2rpp.evaluation.adaptive_accuracy", return_value=3) as adaptive:
            result = evaluate(ThresholdClassifier(10), batches, config, "cpu")
        self.assertEqual(result["samples"], 8)
        self.assertEqual(result["clean"], 75.)
        self.assertEqual(result["attacks"], {"a3@1/255": 37.5, "a3@3/255": 37.5})
        self.assertEqual(adaptive.call_count, 2)
        for call, radius in zip(adaptive.call_args_list, (1, 3)):
            self.assertTrue(torch.equal(call.args[1], self.pixels))
            self.assertTrue(torch.equal(call.args[2], self.labels))
            self.assertEqual(call.kwargs["eps"], radius / 255)
            self.assertEqual(call.kwargs["dataset"], 'cifar10')
        self.assertNotEqual(adaptive.call_args_list[0].kwargs["seed"], adaptive.call_args_list[1].kwargs["seed"])


if __name__ == "__main__":
    unittest.main()
