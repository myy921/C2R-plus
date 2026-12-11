import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from c2rpp.cli import main


class ReferenceEvaluationTests(unittest.TestCase):
    def test_direct_scores_without_student_fitting_and_external_weights_have_no_duration(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            common = ["--dataset", "smoke", "--preset", "smoke", "--device", "cpu",
                      "--threads", "1", "--data-root", folder]
            trained, weights, imported = (root / f"{n}.pt" for n in ("trained", "weights", "imported"))
            main(["reference", *common, "--output", str(trained)])
            payload = torch.load(trained, map_location="cpu", weights_only=True)
            self.assertGreater(payload["reference_fit_seconds"], 0)
            torch.save(payload["state"], weights)
            main(["reference", *common, "--weights", str(weights), "--output", str(imported)])
            self.assertNotIn("reference_fit_seconds", torch.load(imported, weights_only=True))
            scores = []
            for checkpoint in (trained, imported):
                path = checkpoint.with_suffix(".json")
                with patch("c2rpp.cli.fit_student", side_effect=AssertionError("Unexpected student fitting")):
                    main(["evaluate", *common, "--reference-checkpoint", str(checkpoint), "--output", str(path)])
                entry = json.loads(path.read_text())
                self.assertEqual(entry["kind"], "reference-evaluation")
                self.assertNotIn("students", entry)
                self.assertEqual(set(entry["attacks"]), {"pgd@2/255"})
                self.assertGreater(entry["samples"], 0)
                self.assertEqual("reference_fit_seconds" in entry, checkpoint == trained)
                if checkpoint == trained:
                    self.assertEqual(entry["reference_fit_seconds"], payload["reference_fit_seconds"])
                scores.append((entry["clean"], entry["attacks"]))
            self.assertEqual(scores[0], scores[1])


if __name__ == "__main__":
    unittest.main()
