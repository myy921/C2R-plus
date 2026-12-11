"""Summarize evaluation records, inspect sensitivity diagnostics, and export galleries."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from PIL import Image

from .cli import CanvasViews, save_atomic, save_json


def flatten_metrics(student):
    return {"clean": student["clean"], **student["attacks"]}


def distillation_settings(config, reference_training=None):
    """Settings active during distillation, independent of the replicate."""
    settings = dict(config)
    settings.pop("seed", None)
    if reference_training:
        controls = {key: value for key, value in reference_training.items()
                    if value is not None and value != config.get(key)}
        if controls:
            settings["reference_control"] = controls
    if settings.get("method") == "c2r":
        # Earlier releases recorded the unused defaults on the baseline.
        for name in ("matching", "bank_mode", "rrm_lr"):
            settings.pop(name, None)
    return settings


def summarize(paths):
    # A measured seed contributes once per metric. Partially overlapping suites
    # may evaluate the same canvases with different subsets of attacks.
    groups = defaultdict(dict)
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("kind") != "evaluation":
            continue
        cfg = dict(record["config"])
        distillation = record.get("distillation", {})
        d = distillation_settings(distillation, record.get("reference_training"))
        seed = distillation.get("seed", record["seed"])
        source = record.get("artifact_sha256")
        splits = record.get("data_splits", {})
        if "test" in splits and any(s["samples"] != splits["test"]["samples"] for s in record["students"]):
            raise ValueError(f"Student sample count differs from the validation split in {path}")
        if len({s["eval_seed"] for s in record["students"]}) != len(record["students"]):
            raise ValueError(f"Duplicate evaluation student in {path}")
        for key in ("seed", "attacks", "radii", "aa_radii"):
            cfg.pop(key, None)
        signature = json.dumps([d, cfg], sort_keys=True)
        key = (record["dataset"], record["architecture"], d.get("ipc", ""),
               d.get("method", "full-data"), d.get("matching", ""), d.get("bank_mode", ""),
               d.get("rrm_lr", ""), signature, json.dumps(splits, sort_keys=True))
        metrics = [flatten_metrics(s) for s in record["students"]]
        if not metrics or any(m.keys() != metrics[0].keys() for m in metrics):
            raise ValueError(f"Each student must have the same set of metrics in {path}")
        student_ids = tuple(s["eval_seed"] for s in record["students"])
        for metric in metrics[0]:
            observations = tuple(sorted((sid, m[metric]) for sid, m in zip(student_ids, metrics)))
            row = (source, observations)
            runs = groups[key].setdefault(metric, {})
            if seed in runs and runs[seed] != row:
                raise ValueError(f"Conflicting observations for one distillation seed: {path}")
            runs[seed] = row
    if not groups:
        raise ValueError("No evaluation JSON records found")
    rows = []
    for key, by_metric in sorted(groups.items(), key=lambda x: str(x[0])):
        dataset, arch, ipc, method, matching, bank, lr, signature, splits = key
        def append(metric, value, runs):
            sources = {seed: {"evaluation_seeds": [sid for sid, _ in observations],
                              "artifact_sha256": source}
                       for seed, (source, observations) in sorted(runs.items())}
            rows.append(dict(dataset=dataset, architecture=arch, ipc=ipc, method=method, matching=matching,
                             bank=bank, rrm_lr=lr, metric=metric, value=value, distill_seeds=len(runs),
                             configuration=signature, data_splits=splits, run_sources=json.dumps(sources)))
        averages = {metric: mean(mean(value for _, value in obs) for _, obs in runs.values())
                    for metric, runs in by_metric.items()}
        for metric, runs in sorted(by_metric.items()):
            append(metric, averages[metric], runs)
        clean = by_metric["clean"]
        pgd = by_metric.get("pgd@2/255", {})
        if pgd and pgd.keys() == clean.keys() and averages["clean"] > 0:
            append("DR@2/255", 100*(1 - averages["pgd@2/255"] / averages["clean"]), clean)
        keys = [f"{a}@2/255" for a in ("fgsm", "pgd", "cw", "vmi", "jitter")]
        if all(k in by_metric and by_metric[k].keys() == clean.keys() for k in keys):
            append("five-attack-mean@2/255", mean(averages[k] for k in keys), clean)
    return rows


def csv_output(path, rows):
    def write(p):
        with p.open("w", newline="", encoding="utf-8") as out:
            table = csv.DictWriter(out, fieldnames=list(rows[0]))
            table.writeheader()
            table.writerows(rows)
    save_atomic(path, write)


def diagnostics(artifact):
    diag = artifact["diagnostics"]
    if not diag["first_stage_scans"]:
        raise ValueError("Create the canvases with --diagnostics to record RRM terms")
    weight = float(artifact["config"]["anchor_weight"])
    fractions = []
    for scan in diag["first_stage_scans"]:
        anchor, relative = sum(scan["anchor_losses"]), sum(scan["matching_losses"])
        total = weight * anchor + relative
        share = 0.0 if weight == 0 else (100 * weight * anchor / total if total else None)
        fractions.append({"scan": scan["scan"], "lambda": weight,
                          "anchor_share_pct": share})
    result = {"anchor_share": fractions, "query_estimation": diag["query_estimation"],
              "timing_seconds": artifact["timing_seconds"]}
    if "query_sampling" in diag:
        result["query_sampling"] = diag["query_sampling"]
    return result


def gallery(artifact, count, output, expected_method=None):
    if count <= 0:
        raise ValueError("The class count must be positive")
    method = artifact.get("config", {}).get("method")
    if expected_method is not None and method != expected_method:
        raise ValueError(f"Expected a {expected_method} gallery artifact, found {method!r}")
    views = CanvasViews(artifact)
    v = artifact["canvases"]
    count = min(len(v), count)
    ids = [i * len(v) // count for i in range(count)]
    # Four decoded views per class, one stored canvas per class.
    size = 64
    columns = min(4, len(ids))
    rows = (len(ids) + columns - 1) // columns
    strip_width = 4 * size + 3
    im = Image.new("RGB", (columns * strip_width + (columns - 1) * 4,
                           rows * size + (rows - 1) * 2), "white")
    for n, c in enumerate(ids):
        for position, q in enumerate((0, 2, 1, 3)):
            x, _ = views[4*c*v.shape[1] + q]
            tile = x.mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            image = Image.fromarray(tile).resize((size, size), Image.Resampling.NEAREST)
            im.paste(image, ((n % columns) * (strip_width + 4) + position * (size + 1),
                             (n // columns) * (size + 2)))
    save_atomic(output, lambda p: im.save(p, format="PNG"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    metrics = subs.add_parser("metrics")
    metrics.add_argument("runs", type=Path)
    metrics.add_argument("--glob", help="Custom evaluation-file glob relative to the run directory")
    metrics.add_argument("--output", type=Path, required=True)
    for command in ("gallery", "diagnostics", "timing"):
        sub = subs.add_parser(command)
        sub.add_argument("artifact", type=Path)
        sub.add_argument("--output", type=Path, required=True)
        if command == "gallery":
            sub.add_argument("--classes", type=int, default=24)
            sub.add_argument("--method", choices=("c2rpp", "learner-only"),
                             help="Reject a gallery artifact produced by a different method")
    a = p.parse_args(argv)
    if a.command == "metrics":
        patterns = [a.glob] if a.glob else ["**/evaluation*.json", "**/full-data*.json"]
        paths = {path for pattern in patterns for path in a.runs.glob(pattern)
                 if not path.name.endswith(".recipe.json")}
        csv_output(a.output, summarize(sorted(paths)))
        return
    artifact = torch.load(a.artifact, map_location="cpu", weights_only=True)
    if artifact.get("kind") != "canvases":
        raise ValueError("Expected a distillation artifact")
    if a.command == "gallery":
        gallery(artifact, a.classes, a.output, a.method)
    elif a.command == "diagnostics":
        save_json(a.output, diagnostics(artifact))
    else:
        t = artifact["timing_seconds"]
        save_json(a.output, {"seconds": t, "generation_seconds": sum(t[k] for k in
                             ("initialization", "ccr", "student", "targets", "rrm")),
                             "learner_feedback_seconds": t["student"]+t["targets"]+t["rrm"],
                             "environment": artifact["environment"]})


if __name__ == "__main__":
    main()

