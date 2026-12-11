"""Compute Table IV and paired signed-rank tests for Tables I and III from evaluation records."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median, stdev

from .cli import save_json
from .data import SUBSETS
from .report import summarize


LOW_RES = ("cifar10", "cifar100", "tinyimagenet")
RADII = (2, 4, 8)
ATTACKS = ("fgsm", "pgd", "cw", "vmi", "jitter")
ARM_NAMES = ("c2r", "c2rpp")
T_975_DF4 = 2.7764451051977987


def attack_metrics(radius):
    return tuple(f"{attack}@{radius}/255" for attack in ATTACKS)


def load_runs(paths, *, stronger=False):
    """Average the two students per run, retaining pairing and canvas provenance."""
    runs = defaultdict(dict)
    settings = {}
    required = {"clean", "square@2/255", "pgd100x5@2/255"} if stronger else {
        "clean", *(metric for radius in RADII for metric in attack_metrics(radius))}
    selected = required if stronger else required | {"a3@2/255"}
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record.get("kind") != "evaluation" or record.get("architecture") != "convnet"
                or record.get("dataset") not in (*LOW_RES, *SUBSETS)):
            continue
        distill = record.get("distillation", {})
        method = distill.get("method")
        if method not in ARM_NAMES:
            continue
        if method == "c2rpp" and (distill.get("matching") != "relative" or
                                  distill.get("bank_mode") != "refreshed"):
            continue
        key = (record["dataset"], distill["ipc"], method)
        rows = {row["metric"]: row for row in summarize([path]) if row["metric"] in selected}
        if missing := required - rows.keys():
            raise ValueError(f"Missing attack metrics in {path}: {sorted(missing)}")
        seed = distill["seed"]
        clean = rows["clean"]
        full_config = clean["configuration"]
        setting = (full_config, clean["data_splits"])
        if settings.setdefault(key, setting) != setting:
            raise ValueError(f"Different experiment settings in runs for {key}")
        student_ids = json.loads(clean["run_sources"])[str(seed)]["evaluation_seeds"]
        if len(student_ids) != 2:
            raise ValueError(f"Expected two evaluation students per distillation run in {path}")
        values = {metric: row["value"] for metric, row in rows.items()}
        if any(not isfinite(x) or not 0 <= x <= 100 for x in values.values()):
            raise ValueError(f"Invalid percentage in {path}")
        observation = (values, student_ids, clean["data_splits"], json.loads(full_config)[1],
                       record["artifact_sha256"])
        if runs[key].setdefault(seed, observation) != observation:
            raise ValueError(f"Conflicting evaluations for {key} at seed {seed}")
    return runs


def paired_observations(runs, dataset, ipc):
    baseline, proposed = [runs.get((dataset, ipc, method), {}) for method in ARM_NAMES]
    if len(baseline) != 5 or baseline.keys() != proposed.keys():
        raise ValueError(f"{dataset} IPC={ipc}: expected five matching distillation seeds "
                         f"for C2R and C2R++, found {sorted(baseline)} and {sorted(proposed)}")
    for seed in sorted(baseline):
        left, right = baseline[seed], proposed[seed]
        # Match evaluation students, data splits and evaluation config; each method has its own canvases.
        if left[1:4] != right[1:4]:
            raise ValueError(f"{dataset} IPC={ipc} seed={seed}: evaluation pairing differs")
        yield seed, (left, right)


def paired_runs(runs, dataset, ipc):
    return [(left[0], right[0]) for _, (left, right) in paired_observations(runs, dataset, ipc)]


def signed_rank(differences):
    """Exact paired sign randomization: discard zeros, average the ranks of tied magnitudes."""
    nonzero = sorted((d for d in differences if d), key=abs)
    next_rank = 1
    negative = 0
    distribution = {0: 1}
    for _, group in groupby(nonzero, key=abs):
        tied = list(group)
        rank2 = 2 * next_rank + len(tied) - 1  # Twice the midrank is always an integer.
        next_rank += len(tied)
        negative += rank2 * sum(d < 0 for d in tied)
        for _ in tied:
            updated = distribution.copy()
            for total, ways in distribution.items():
                updated[total + rank2] = updated.get(total + rank2, 0) + ways
            distribution = updated
    total_ways = 2 ** len(nonzero)
    upper = sum(n for rank, n in distribution.items() if rank >= negative) / total_ways
    lower = sum(n for rank, n in distribution.items() if rank <= negative) / total_ways
    return dict(wins=sum(d > 0 for d in differences), ties=len(differences)-len(nonzero),
                losses=sum(d < 0 for d in differences), negative_rank_sum=negative/2,
                p_greater=lower, p_two_sided=min(1., 2 * min(upper, lower)))


def setting_ranks(runs):
    metrics = [metric for r in RADII for metric in attack_metrics(r)]
    output = {}
    for name, datasets, ipcs in (("table_I", LOW_RES, (1, 5, 10, 30, 50)),
                                 ("table_III", SUBSETS, (1, 10, 50))):
        differences = {}
        for dataset in datasets:
            for ipc in ipcs:
                run_gains = []
                for _, arms in paired_observations(runs, dataset, ipc):
                    counts = []
                    for values, students, splits, _, _ in arms:
                        n = json.loads(splits).get("test", {}).get("samples", 0) * len(students)
                        if n <= 0:
                            raise ValueError("Signed ranks require the held-out sample count")
                        # Every raw percentage is 100 * correct / number evaluated.
                        # Restore the integer totals before subtraction to preserve real ties.
                        implied = [values[key] * n / 100 for key in metrics]
                        if any(abs(round(x) - x) > 1e-6 for x in implied):
                            raise ValueError("Signed ranks need full-precision run records, not rounded scores")
                        counts.append(Fraction(100 * sum(map(round, implied)), n * len(metrics)))
                    run_gains.append(counts[1] - counts[0])
                differences[f"{dataset}/ipc={ipc}"] = mean(run_gains)
        output[name] = dict(**signed_rank(list(differences.values())),
                            setting_gains_pp={k: float(v) for k, v in differences.items()})
    return output


def table_iv(runs, panel, stronger=None):
    result = {}
    if panel == "ranks":
        return setting_ranks(runs)
    if panel in ("a", "all"):
        if stronger is None:
            raise ValueError("Panel (a) requires both main and stronger-attacks evaluations")
        rows = []
        for dataset in LOW_RES:
            for ipc in (10, 50):
                source = dict(paired_observations(runs, dataset, ipc))
                checks = dict(paired_observations(stronger, dataset, ipc))
                if source.keys() != checks.keys():
                    raise ValueError(f"{dataset} IPC={ipc}: different distillation seeds across attack suites")
                for col, method in enumerate(ARM_NAMES):
                    accuracies = defaultdict(list)
                    for seed, arms in source.items():
                        main, extra = arms[col], checks[seed][col]
                        if main[1:] != extra[1:]:
                            raise ValueError(f"{dataset} IPC={ipc} {method} seed={seed}: "
                                             "different students, configuration, splits, or canvases across suites")
                        if "a3@2/255" not in main[0]:
                            raise ValueError(f"{dataset} IPC={ipc}: Table II AutoAttack result missing")
                        accuracies["AutoAttack"].append(main[0]["a3@2/255"])
                        accuracies["PGD-100x5"].append(extra[0]["pgd100x5@2/255"])
                        accuracies["Square"].append(extra[0]["square@2/255"])
                    for attack, values in accuracies.items():
                        rows.append(dict(dataset=dataset, ipc=ipc, method=method, attack=attack,
                                         accuracy_pct=mean(values)))
        result["attack_accuracy"] = rows
    if panel in ("b", "both", "all"):
        rows = []
        metrics = [metric for radius in RADII for metric in attack_metrics(radius)]
        for dataset in LOW_RES:
            for ipc in (10, 50):
                gains = [mean(b[k] - a[k] for k in metrics)
                         for a, b in paired_runs(runs, dataset, ipc)]
                gain = mean(gains)
                half_width = T_975_DF4 * stdev(gains) / sqrt(len(gains))
                rows.append(dict(dataset=dataset, ipc=ipc, mean_gain_pp=gain,
                                 ci95_low_pp=gain-half_width, ci95_high_pp=gain+half_width))
        result["paired_gains"] = rows
    if panel in ("c", "both", "all"):
        rows = []
        for label in (*LOW_RES, "imagenet_subsets"):
            high_res = label == "imagenet_subsets"
            datasets = tuple(SUBSETS) if high_res else (label,)
            ipcs = (1, 10, 50) if high_res else (1, 5, 10, 30, 50)
            # Compute each setting's sample SD across runs, then pool SDs, never raw accuracies.
            pooled = defaultdict(list)
            for dataset in datasets:
                for ipc in ipcs:
                    observations = list(paired_runs(runs, dataset, ipc))
                    for endpoint, metrics in [("clean", ("clean",))] + [
                        (f"{radius}/255", attack_metrics(radius)) for radius in RADII
                    ]:
                        for column, method in enumerate(ARM_NAMES):
                            for metric in metrics:
                                pooled[endpoint, method].append(stdev(pair[column][metric]
                                                                     for pair in observations))
            for (endpoint, method), deviations in pooled.items():
                rows.append(dict(dataset=label, method=method, endpoint=endpoint,
                                 median_sd_pp=median(deviations), settings=len(deviations)))
        result["median_sds"] = rows
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--panel", choices=("a", "b", "c", "both", "all", "ranks"), default="both",
                        help="both computes b,c; all computes a,b,c; ranks tests Table I/III setting gains")
    parser.add_argument("--glob", default="**/evaluation.json", help="Main-table evaluation records")
    parser.add_argument("--strong-glob", default="**/evaluation-stronger.json",
                        help="PGD-100x5 and Square evaluations for panel (a)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = load_runs(sorted(args.runs.glob(args.glob)))
    stronger = load_runs(sorted(args.runs.glob(args.strong_glob)), stronger=True) if args.panel in ("a", "all") else None
    save_json(args.output, table_iv(runs, args.panel, stronger))


if __name__ == "__main__":
    main()
