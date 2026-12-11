"""Regression coverage for paired plots and experiment provenance."""

import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from PIL import Image

from c2rpp.cli import file_digest
from c2rpp.figures import (DATA_LABELS, DEFAULT_RATE, DR, dr_plot, efficiency_plot, main as figures_cli,
                           paired, read_points)
from c2rpp.report import csv_output, gallery, summarize


class FigureReportingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = []

    def record(self, dataset, method, *, ipc=30, seed=0, student=3, train="training", test="test",
               store_canvas=False, cycles=10, rrm_lr=DEFAULT_RATE):
        cfg = {"method": method, "ipc": ipc, "seed": seed, "cycles": cycles, "matching": "relative",
               "bank_mode": "refreshed", "rrm_lr": rrm_lr}
        splits = {"train": {"sha256": hashlib.sha256(train.encode()).hexdigest(), "samples": 40},
                  "test": {"sha256": hashlib.sha256(test.encode()).hexdigest(), "samples": 20}}
        source = f"artifact-{dataset}-{method}-{ipc}-{seed}-{rrm_lr}"
        if store_canvas:
            path = self.root / dataset / "convnet" / f"seed-{seed}" / f"ipc-{ipc}" / method / "canvases.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            times = dict(initialization=1, ccr=10, student=0, targets=0, rrm=0)
            torch.save(dict(kind="canvases", dataset=dataset, architecture="convnet", seed=seed, config=cfg,
                            data_splits={"train": splits["train"]}, environment={"device": "cpu"},
                            timing_seconds=times), path)
            source = file_digest(path)
        attacks = {f"{a}@2/255": 30 for a in ("fgsm", "pgd", "cw", "vmi", "jitter")}
        record = dict(kind="evaluation", dataset=dataset, architecture="convnet", data_splits=splits,
                      config={"seed": seed}, seed=seed, students=[dict(eval_seed=student, samples=20,
                                                                      clean=50, attacks=attacks)])
        if method != "full-data":
            record.update(distillation=cfg, artifact_sha256=source)
        path = self.root / f"evaluation-{len(self.files)}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        self.files.append(path)

    def points(self):
        out = self.root / "metrics.csv"
        csv_output(out, summarize(self.files))
        return read_points(out, None)

    def test_c2r_metadata_and_unequal_pairs(self):
        self.record("cifar100", "c2r")
        row = summarize(self.files)[0]
        self.assertEqual((row["matching"], row["bank"], row["rrm_lr"]), ("", "", ""))
        self.assertNotIn("matching", json.loads(row["configuration"])[0])
        sources = json.loads(row["run_sources"])
        self.assertEqual(sources["0"]["evaluation_seeds"], [3])
        for different in ({"seed": 1}, {"student": 9}, {"test": "another-test"},
                          {"train": "other-images"}, {"cycles": 1}):
            with self.subTest(change=different):
                self.files = self.files[:1]
                self.record("cifar100", "c2rpp", **different)
                pts = self.points()
                with self.assertRaisesRegex(ValueError, "Paired observations"):
                    paired([pts["cifar100", m, 30, DEFAULT_RATE, DR] for m in ("c2r", "c2rpp")],
                           varying=("method", "matching", "bank_mode", "rrm_lr"))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting extra required")
    def test_dr_full_data_references(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        for dataset in DATA_LABELS:
            for method in ("c2r", "c2rpp", "full-data"):
                self.record(dataset, method)
        pts = self.points()
        for mode, y in (("published", 100*(1 - 20.4/86.4)), ("measured", 40.0)):
            fig = dr_plot(plt, pts, mode)
            self.assertAlmostEqual(fig.axes[-1].lines[-1].get_ydata()[0], y)
        external = self.root / "external.csv"
        external.write_text("dataset,ipc,method,metric,value\nimagenette,30,mtt,DR@2/255,60.5\n")
        out = self.root / "dr.pdf"
        figures_cli(["dr", "--metrics", str(self.root/"metrics.csv"), "--baseline-csv", str(external),
                     "--output", str(out)])
        self.assertEqual(out.read_bytes()[:5], b"%PDF-")

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting extra required")
    def test_efficiency_uses_exact_evaluated_canvases(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        for ipc in (30, 50):
            for method in ("c2r", "c2rpp"):
                self.record("cifar100", method, ipc=ipc, store_canvas=True)
        pts = self.points()
        fig = efficiency_plot(plt, pts, self.root)
        self.assertEqual(len(fig.axes[0].collections), 4)
        out = self.root / "efficiency.pdf"
        figures_cli(["efficiency", "--metrics", str(self.root/"metrics.csv"), "--runs", str(self.root),
                     "--output", str(out)])
        self.assertEqual(out.read_bytes()[:5], b"%PDF-")
        wrong_file = self.root / "cifar100/convnet/seed-0/ipc-30/c2rpp/canvases.pt"
        wrong_file.write_bytes(b"another run, same filename")
        with self.assertRaisesRegex(ValueError, "evaluated artifact"):
            efficiency_plot(plt, pts, self.root)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting extra required")
    def test_sensitivity_trajectory_and_matched_endpoints(self):
        for dataset in ("cifar100", "tinyimagenet"):
            for lr in (0.0, DEFAULT_RATE):
                self.record(dataset, "c2rpp", rrm_lr=lr)
            experiments = {"lambda-0": (0.0, 32), "lambda-0.03": (0.03, 32),
                           "sensitivity-default": (0.1, 32), "lambda-0.3": (0.3, 32),
                           "queries-8": (0.1, 8), "queries-16": (0.1, 16)}
            for experiment, (weight, queries) in experiments.items():
                diagnostic = self.root / dataset / f"convnet/seed-0/ipc-30/{experiment}/canvases.pt"
                diagnostic.parent.mkdir(parents=True)
                scans = [{"scan": scan, "anchor_losses": [1.0], "matching_losses": [0.5]}
                         for scan in (1, 10)]
                error = [{"queries": queries, "mean_absolute_pair_gap_error": 1.0/queries}]
                artifact = dict(dataset=dataset, architecture="convnet", kind="canvases", seed=0,
                                config={"ipc": 30, "method": "c2rpp", "matching": "relative",
                                        "bank_mode": "refreshed", "queries": queries,
                                        "anchor_weight": weight, "diagnostics": True},
                                data_splits={"train": {"sha256": hashlib.sha256(b"training").hexdigest(),
                                                       "samples": 40}},
                                diagnostics={"first_stage_scans": scans, "query_estimation": error},
                                timing_seconds={})
                torch.save(artifact, diagnostic)
        self.points()
        out = self.root / "sensitivity.pdf"
        args = ["sensitivity", "--metrics", str(self.root/"metrics.csv"), "--runs", str(self.root),
                "--output", str(out)]
        figures_cli(args)
        self.assertEqual(out.read_bytes()[:5], b"%PDF-")
        # Both learning-rate arms have paired clean scores at seeds 0 and 1,
        # but only seed 0 has a PGD score. A combined panel needs the same runs.
        for lr in (0.0, DEFAULT_RATE):
            self.record("cifar100", "c2rpp", seed=1, student=9, rrm_lr=lr)
            path = self.files[-1]
            record = json.loads(path.read_text(encoding="utf-8"))
            record["students"][0]["attacks"] = {}
            path.write_text(json.dumps(record), encoding="utf-8")
        self.points()
        with self.assertRaisesRegex(ValueError, "run seeds"):
            figures_cli(args)

    def test_gallery_class_selection_and_display_order(self):
        size = 32
        images = torch.zeros(10, 1, 3, size, size)
        for c in range(10):
            for q in range(4):
                y, x = divmod(q, 2)
                images[c, 0, :, y*16:y*16+16, x*16:x*16+16] = (20*c + q)/255
        artifact = {"canvases": images, "labels": torch.arange(10).reshape(10, 1), "dataset": "cifar10"}
        out = self.root / "gallery.png"
        gallery(artifact, 3, out)
        with Image.open(out) as grid:
            for position, c in enumerate((0, 3, 6)):
                pixels = [grid.getpixel((position*263 + q*65, 0))[0] for q in range(4)]
                self.assertEqual(pixels, [20*c+k for k in (0, 2, 1, 3)])
        artifact["config"] = {"method": "learner-only"}
        with self.assertRaisesRegex(ValueError, "Expected a c2rpp"):
            gallery(artifact, 3, out, "c2rpp")


if __name__ == "__main__":
    unittest.main()
