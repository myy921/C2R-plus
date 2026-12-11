"""Plot Figures 4 and 6 from evaluated runs, or export a drop-rate comparison."""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from importlib.resources import files
import json
import math
from pathlib import Path
from statistics import mean

import torch

from .cli import file_digest, read_preset, save_atomic
from .report import diagnostics, distillation_settings


DATA_LABELS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100",
               "tinyimagenet": "TinyImageNet", "imagenette": "ImageNette"}
LABELS = {"sre2l": "SRe²L", "rome": "ROME", "mtt": "MTT",
          "c2r": "C²R", "c2rpp": "C²R++", "full-data": "Full data"}
COLORS = {"sre2l": "#8667a4", "rome": "#729064", "mtt": "#99825b",
          "c2r": "#4685ac", "c2rpp": "#c44940", "full-data": "#4f5051"}
ROBUST = "five-attack-mean@2/255"
DR = "DR@2/255"
PGD = "pgd@2/255"
DEFAULT_RATE = 0.01
DATA_PAIR = ("cifar100", "tinyimagenet")


@dataclass
class Point:
    value: float
    runs: dict
    splits: dict
    configuration: list
    device: str


def paired(points, *, varying=()):
    """Require equal splits, distillation seeds, evaluation students and control settings."""
    first = points[0]
    for point in points:
        if not point.runs or not all(point.splits.get(k, {}).get("sha256") for k in ("train", "test")):
            raise ValueError("Pairing requires run seeds and fingerprints for both data splits. "
                             "Evaluate canvases carrying their training fingerprint and rebuild the metrics CSV.")
        if not isinstance(point.configuration, list) or len(point.configuration) != 2:
            raise ValueError("Missing configuration for paired observations")
        for seed, run in point.runs.items():
            if not run.get("evaluation_seeds"):
                raise ValueError(f"Missing evaluation seeds for distillation seed {seed}")
    def seed_map(point):
        return {s: sorted(r["evaluation_seeds"]) for s, r in point.runs.items()}
    def controlled(config):
        return {k: v for k, v in config.items() if k not in varying}
    for point in points[1:]:
        if point.splits != first.splits or seed_map(point) != seed_map(first):
            raise ValueError("Paired observations require the same train/test splits, run seeds and evaluation seeds.")
        if controlled(point.configuration[1]) != controlled(first.configuration[1]):
            raise ValueError("Paired observations have different evaluation settings.")
        # The full-data reference trains directly on real examples and has no distillation settings.
        if point.configuration[0] and first.configuration[0]:
            if controlled(point.configuration[0]) != controlled(first.configuration[0]):
                raise ValueError("Paired observations have different distillation settings.")


def read_points(path, baseline_path, *, paper_curves=False):
    """Look up means by dataset, method, IPC, RRM rate and metric."""
    points = {}
    defaults = read_preset("paper")
    for source in (path, baseline_path):
        if source is None:
            continue
        with source.open(encoding="utf-8-sig", newline="") as stream:
            table = csv.DictReader(stream)
            required = {"dataset", "ipc", "method", "metric", "value"}
            if not required.issubset(table.fieldnames or ()):
                raise ValueError(f"{source} must include {sorted(required)}")
            for line, row in enumerate(table, 2):
                method, metric = row["method"].lower(), row["metric"]
                if row.get("architecture", "convnet") != "convnet" or method not in LABELS:
                    continue
                if metric not in (DR, "clean", PGD, ROBUST, "generation-minutes"):
                    continue
                if source == baseline_path and method in ("c2r", "c2rpp", "full-data"):
                    raise ValueError("Use the primary metrics CSV for C²R, C²R++ and full-data results.")
                if method == "c2rpp" and (row.get("matching", "relative") != "relative"
                                         or row.get("bank", "refreshed") != "refreshed"):
                    continue
                rate = float(row.get("rrm_lr") or DEFAULT_RATE) if method == "c2rpp" else DEFAULT_RATE
                configuration = json.loads(row.get("configuration") or "[]")
                if paper_curves and configuration and method in ("c2r", "c2rpp"):
                    distill = configuration[0]
                    controls = ("stages", "cycles", "student_epochs", "anchor_weight", "queries", "diagnostics")
                    if ("reference_control" in distill or distill.get("time_budget_seconds") is not None
                            or any(distill.get(k, defaults[k]) != defaults[k] for k in controls)
                            or rate not in (0.0, DEFAULT_RATE)):
                        continue
                ipc = int(row["ipc"]) if row["ipc"] else None
                key = row["dataset"], method, ipc, rate, metric
                value = float(row["value"])
                if not math.isfinite(value) or key in points:
                    raise ValueError(f"Invalid or ambiguous metric at {source}:{line} for {key}. "
                                     "Select one matched configuration per curve.")
                points[key] = Point(value, json.loads(row.get("run_sources") or "{}"),
                                    json.loads(row.get("data_splits") or "{}"),
                                    configuration, row.get("device", ""))
    return points


def series(points, dataset, method, metric):
    pairs = [(ipc, point.value) for (d, m, ipc, rate, what), point in points.items()
             if (d, m, rate, what) == (dataset, method, DEFAULT_RATE, metric) and ipc is not None]
    return sorted(pairs)


def required(points, key):
    if key not in points:
        raise ValueError(f"Missing observation {key}. Include its run in the metrics CSV.")
    return points[key]


def dr_plot(plt, points, reference="published"):
    published_path = files("c2rpp").joinpath("presets", "dr_full_data.json")
    published = json.loads(published_path.read_text(encoding="utf-8"))["accuracy_percent"]
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 2.8), sharey=True, layout="constrained")
    handles = {}
    for ax, (dataset, title) in zip(axes, DATA_LABELS.items()):
        local_full = None
        if reference == "published":
            values = published[dataset]
            full = 100 * (1 - values["pgd"] / values["clean"])
        elif reference == "measured":
            local_full = required(points, (dataset, "full-data", None, DEFAULT_RATE, DR))
            full = local_full.value
        else:
            raise ValueError(f"Unknown full-data reference: {reference}")
        curves = {m: series(points, dataset, m, DR) for m in LABELS if m != "full-data"}
        c2rpp = curves["c2rpp"]
        if not c2rpp or [x for x, _ in curves["c2r"]] != [x for x, _ in c2rpp]:
            raise ValueError(f"DR needs C²R and C²R++ observations at matching IPCs for {dataset}.")
        for ipc, _ in c2rpp:
            arms = [required(points, (dataset, m, ipc, DEFAULT_RATE, DR)) for m in ("c2r", "c2rpp")]
            if local_full is not None:
                arms.append(local_full)
            paired(arms, varying=("method", "matching", "bank_mode", "rrm_lr"))
        for method, pairs in curves.items():
            if pairs:
                xs, ys = zip(*pairs)
                line, = ax.plot(xs, ys, "o-", ms=3, color=COLORS[method], label=LABELS[method])
                handles[method] = line
        full_label = "Full data (DD-RobustBench)" if reference == "published" else "Full data (local)"
        handles["full-data"] = ax.axhline(full, ls="--", lw=1, color=COLORS["full-data"], label=full_label)
        avg = mean(y for _, y in c2rpp)
        ax.annotate("", xy=(0.78, full), xytext=(0.78, avg), xycoords=("axes fraction", "data"),
                    arrowprops=dict(arrowstyle="<->", color="#444", lw=0.8))
        ax.text(0.77, (full + avg) / 2, f"{full - avg:+.1f} pp ", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7, bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.5))
        ax.set(title=title, xlabel="IPC", xticks=[x for x, _ in c2rpp])
    axes[0].set_ylabel("PGD drop rate (%)")
    ordered = [handles[m] for m in LABELS if m in handles]
    fig.legend(handles=ordered, loc="outside lower center", ncol=len(ordered), frameon=False)
    return fig


def _artifacts(root, dataset, experiment):
    if root is None:
        raise ValueError("Pass the study directory with --runs.")
    paths = sorted(root.glob(f"{dataset}/convnet/seed-*/ipc-*/{experiment}/canvases.pt"))
    for path in paths:
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        cfg = data.get("config", {})
        if data.get("kind") != "canvases" or data.get("dataset") != dataset or data.get("architecture") != "convnet":
            raise ValueError(f"Artifact metadata do not match its study path: {path}")
        yield path, data, cfg


def sensitivity_plot(plt, points, runs, diagnostic_seed=None):
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.7), layout="constrained")
    weights = (0.0, 0.03, 0.1, 0.3)
    qs = (8, 16, 32)
    lambda_runs = {0.0: "lambda-0", 0.03: "lambda-0.03",
                   0.1: "sensitivity-default", 0.3: "lambda-0.3"}
    query_runs = {8: "queries-8", 16: "queries-16", 32: "sensitivity-default"}
    for position, dataset in enumerate(DATA_PAIR):
        color = ("#326c9d", "#ae5c3d")[position]
        label = DATA_LABELS[dataset]
        arms = {(rate, metric): required(points, (dataset, "c2rpp", 30, rate, metric))
                for rate in (0.0, DEFAULT_RATE) for metric in ("clean", PGD)}
        paired(list(arms.values()), varying=("rrm_lr",))
        for rate in (0.0, DEFAULT_RATE):
            if arms[rate, "clean"].runs != arms[rate, PGD].runs:
                raise ValueError("Sensitivity clean and PGD metrics identify different canvases.")
        deltas = [arms[DEFAULT_RATE, metric].value - arms[0.0, metric].value for metric in ("clean", PGD)]
        x = [i + (position - 0.5) * 0.34 for i in (0, 1)]
        axes[0].bar(x, deltas, 0.32, color=color, label=label)
        anchors, errors = defaultdict(list), defaultdict(list)
        lambda_seeds, query_seeds = {}, {}

        def actual_artifacts(experiment, expected):
            selected = []
            for path, data, cfg in _artifacts(runs, dataset, experiment):
                if cfg.get("ipc") != 30 or (diagnostic_seed is not None and data["seed"] != diagnostic_seed):
                    continue
                if (cfg.get("method") != "c2rpp" or not cfg.get("diagnostics")
                        or any(cfg.get(key) != value for key, value in expected.items())):
                    raise ValueError(f"Unexpected full-method sensitivity configuration: {path}")
                if data.get("data_splits", {}).get("train") != arms[DEFAULT_RATE, "clean"].splits["train"]:
                    raise ValueError(f"Sensitivity diagnostic and accuracy arms use different training splits: {path}")
                selected.append((path, data))
            if not selected:
                raise ValueError(f"Missing actual sensitivity runs for {dataset}/{experiment}")
            return selected

        for weight, experiment in lambda_runs.items():
            selected = actual_artifacts(experiment, {"anchor_weight": weight, "queries": 32})
            lambda_seeds[weight] = {data["seed"] for _, data in selected}
            for path, data in selected:
                for row in diagnostics(data)["anchor_share"]:
                    if row["lambda"] != weight:
                        raise ValueError(f"Anchor share was not measured at the run's lambda: {path}")
                    val = row["anchor_share_pct"]
                    if val is None:
                        raise ValueError(f"Anchor share is undefined for {path}")
                    anchors[row["scan"], weight].append(val)
        for queries, experiment in query_runs.items():
            selected = actual_artifacts(experiment, {"anchor_weight": 0.1, "queries": queries})
            query_seeds[queries] = {data["seed"] for _, data in selected}
            for path, data in selected:
                rows = diagnostics(data)["query_estimation"]
                if len(rows) != 1 or rows[0]["queries"] != queries:
                    raise ValueError(f"Query error was not measured from an actual Q={queries} run: {path}")
                errors[queries].append(rows[0]["mean_absolute_pair_gap_error"])
        seed_sets = [*lambda_seeds.values(), *query_seeds.values()]
        if any(seeds != seed_sets[0] for seeds in seed_sets[1:]):
            raise ValueError(f"Sensitivity arms use different distillation seeds for {dataset}")
        for scan in (1, 10):
            if any(len(anchors[scan, w]) != len(seed_sets[0]) for w in weights):
                raise ValueError(f"Missing scan {scan} at one or more weights for {dataset}. Run the sensitivity study.")
            style = "o-" if scan == 1 else "s--"
            axes[1].plot(range(4), [mean(anchors[scan,w]) for w in weights], style,
                         color=color, ms=3, label=f"{label}, scan {scan}")
        if any(len(errors[q]) != len(seed_sets[0]) for q in qs):
            raise ValueError(f"Missing actual-query errors for {dataset}.")
        axes[2].plot(qs, [mean(errors[q]) for q in qs], "o-", color=color, ms=3)
    axes[0].axhline(0, color="0.4", lw=0.7)
    axes[0].set(xticks=(0, 1), xticklabels=("Clean", "PGD"), ylabel="Accuracy change (pp)",
                title="RRM step: 0 to 0.01")
    axes[1].set(xticks=range(4), xticklabels=("0", ".03", ".1", ".3"), xlabel=r"Reference weight $\lambda$",
                ylabel="Anchor share (%)")
    axes[2].set(xticks=qs, xlabel="Queries per class", ylabel="Mean absolute gap error")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4,
               frameon=False, columnspacing=0.9, fontsize=8)
    return fig


def efficiency_plot(plt, points, runs):
    dataset = "cifar100"
    if runs is None:
        raise ValueError("Pass the study directory with --runs.")
    fig, ax = plt.subplots(figsize=(4.6, 3.25), layout="constrained")
    times = defaultdict(list)
    devices = set()
    baseline_ipcs = [ipc for ipc, _ in series(points, dataset, "c2r", ROBUST)]
    full_ipcs = [ipc for ipc, _ in series(points, dataset, "c2rpp", ROBUST)]
    if baseline_ipcs != full_ipcs or not {30, 50}.issubset(full_ipcs):
        raise ValueError("Efficiency curves need matched IPCs including IPC=30,50.")
    clean = series(points, dataset, "c2rpp", "clean")
    clean_at = dict(clean)
    for ipc in full_ipcs:
        arms = {m: required(points, (dataset, m, ipc, DEFAULT_RATE, ROBUST)) for m in ("c2r", "c2rpp")}
        clean_point = required(points, (dataset, "c2rpp", ipc, DEFAULT_RATE, "clean"))
        paired([arms["c2r"], arms["c2rpp"], clean_point], varying=("method", "matching", "bank_mode", "rrm_lr"))
        if clean_point.runs != arms["c2rpp"].runs:
            raise ValueError("C²R++ clean and robust metrics identify different canvases.")
        if ipc not in (30, 50):
            continue
        for method, point in arms.items():
            for seed, source in point.runs.items():
                path = runs / dataset / "convnet" / f"seed-{int(seed)}" / f"ipc-{ipc}" / method / "canvases.pt"
                if not path.is_file() or file_digest(path) != source["artifact_sha256"]:
                    raise ValueError(f"Timed canvases must match the evaluated artifact for seed {seed}: {path}")
                data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if (data.get("kind") != "canvases" or data.get("dataset") != dataset
                        or data.get("architecture") != "convnet" or data.get("seed") != int(seed)
                        or distillation_settings(data["config"]) != point.configuration[0]
                        or data["data_splits"]["train"] != point.splits["train"]):
                    raise ValueError(f"Timed artifact and evaluated configuration differ: {path}")
                t = data["timing_seconds"]
                seconds = sum(t[k] for k in ("initialization", "ccr", "student", "targets", "rrm"))
                if seconds <= 0 or not math.isfinite(seconds):
                    raise ValueError(f"Invalid total timing in {path}")
                times[method, ipc].append(seconds / 60)
                env = data["environment"]
                devices.add(env.get("gpu") or env["device"])
    if len(devices) != 1:
        raise ValueError("Timing records must come from the same device. Inspect the efficiency study artifacts.")
    for m in ("rome", "mtt", "sre2l"):
        for ipc, minutes in series(points, dataset, m, "generation-minutes"):
            if ipc in (30, 50):
                time_point = required(points, (dataset, m, ipc, DEFAULT_RATE, "generation-minutes"))
                if time_point.device not in devices:
                    raise ValueError("External timing rows require the same device as the distillation artifacts.")
                if minutes <= 0:
                    raise ValueError("Generation times must be positive")
                times[m, ipc].append(minutes)
    longest = max(mean(vals) for vals in times.values())
    for method in LABELS:
        pairs = series(points, dataset, method, ROBUST)
        if not pairs:
            continue
        xs, ys = zip(*pairs)
        ax.plot(xs, ys, "o-", color=COLORS[method], ms=3, label=LABELS[method])
        for ipc, y in pairs:
            if (method, ipc) in times:
                minutes = mean(times[method, ipc])
                ax.scatter(ipc, y, s=290*minutes/longest, facecolor=COLORS[method], alpha=0.20, linewidths=0)
                dy = 6 if method == "c2rpp" else -11
                ax.annotate(f"{minutes:.1f}", (ipc, y), xytext=(4, dy), textcoords="offset points", fontsize=7)
    xs, ys = full_ipcs, [clean_at[ipc] for ipc in full_ipcs]
    ax.plot(xs, ys, "o--", ms=3, color="#df8936", label="C²R++ clean")
    ax.set(xticks=xs, xlabel="Images per class (IPC)", ylabel="Test accuracy (%)",
           title=f"CIFAR-100 · generation time (min)\n{next(iter(devices))}")
    ax.margins(x=0.13)
    ax.legend(loc="best", fontsize=8, frameon=False)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", choices=("dr", "sensitivity", "efficiency"))
    p.add_argument("--metrics", required=True, type=Path, help="CSV written by c2rpp.report metrics")
    p.add_argument("--runs", type=Path, help="c2rpp.study output root for sensitivity or timing")
    p.add_argument("--baseline-csv", type=Path, help="Optional measured baseline metrics in long CSV format")
    p.add_argument("--dr-reference", choices=("published", "measured"),
                   help="Full-data DR reference: DD-RobustBench (default) or paired local evaluations")
    p.add_argument("--diagnostic-seed", type=int,
                   help="Optional single distillation seed for the full-method sensitivity diagnostics")
    p.add_argument("--output", required=True, type=Path, help="Destination PDF")
    a = p.parse_args(argv)
    if a.output.suffix.lower() != ".pdf":
        p.error("--output needs a .pdf extension")
    if a.dr_reference and a.figure != "dr":
        p.error("--dr-reference applies to the DR figure")
    if a.diagnostic_seed is not None and a.figure != "sensitivity":
        p.error("--diagnostic-seed applies to the sensitivity figure")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Plotting requires matplotlib. Install c2rpp[plots].") from exc
    points = read_points(a.metrics, a.baseline_csv, paper_curves=True)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix",
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3}):
        if a.figure == "dr":
            fig = dr_plot(plt, points, a.dr_reference or "published")
        elif a.figure == "sensitivity":
            fig = sensitivity_plot(plt, points, a.runs, a.diagnostic_seed)
        else:
            fig = efficiency_plot(plt, points, a.runs)
        try:
            save_atomic(a.output, lambda tmp: fig.savefig(tmp, format="pdf", bbox_inches="tight"))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
