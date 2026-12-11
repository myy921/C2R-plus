"""Render the two panels of Figure 5 from the CIFAR-100 IPC=30 analysis study."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from .cli import file_digest, save_atomic


SLATE, COPPER, INK = "#627EAB", "#C17E59", "#343434"
STUDY = Path("cifar100/convnet")
CUTS = [-2, -.5, 0, .5, 2]


def seed_dirs(root, variants):
    found = []
    for base in sorted((root / STUDY).glob("seed-*/ipc-30")):
        if any((base / name / "canvases.pt").is_file() for name in variants):
            found.append(base)
    if not found:
        raise ValueError(f"No CIFAR-100 IPC=30 analysis artifacts under {root / STUDY}")
    return found


def loss_traces(root):
    averaged = {"relative": [], "absolute": []}
    common_scans = None
    for base in seed_dirs(root, ("pairwise-analysis", "absolute-analysis")):
        pair_id = None
        for variant, matching in (("pairwise-analysis", "relative"), ("absolute-analysis", "absolute")):
            path = base / variant / "canvases.pt"
            data = torch.load(path, weights_only=True, map_location="cpu")
            cfg = data["config"]
            if (data["kind"], data["dataset"], data["architecture"], cfg["ipc"], cfg["method"],
                cfg["matching"], cfg["bank_mode"]) != ("canvases", "cifar100", "convnet", 30, "c2rpp",
                                                       matching, "refreshed"):
                raise ValueError(f"Unexpected analysis configuration in {path}")
            identity = (data["seed"], data["data_splits"]["train"], data["reference_sha256"])
            if pair_id is not None and identity != pair_id:
                raise ValueError(f"Unpaired initial seeds, references or data splits under {base}")
            pair_id = identity
            trajectory = data["diagnostics"].get("first_stage_trajectory", [])
            scans = [row["scan"] for row in trajectory]
            if scans != list(range(cfg["cycles"] + 1)) or (common_scans is not None and scans != common_scans):
                raise ValueError(f"Incomplete or inconsistent stage-zero trajectory in {path}")
            if any(not math.isfinite(row[k]) for row in trajectory for k in ("student_loss", "reference_loss")):
                raise ValueError(f"Non-finite loss in {path}")
            common_scans = scans
            averaged[matching].append(trajectory)
    # The published panel marks the initial, middle and final scans of stage zero.
    positions = sorted({0, (len(common_scans) - 1) // 2, len(common_scans) - 1})
    traces = {matching: {key: [mean(run[pos][key] for run in runs) for pos in positions]
                         for key in ("student_loss", "reference_loss")} for matching, runs in averaged.items()}
    return positions, traces


def margin_shares(root):
    runs = {"c2r": [], "c2rpp": []}
    split = None
    for base in seed_dirs(root, ("pairwise-analysis",)):
        arms = {}
        for variant, method in (("c2r", "c2r"), ("pairwise-analysis", "c2rpp")):
            folder = base / variant
            digest = file_digest(folder / "canvases.pt")
            records = {}
            for path in sorted(folder.glob("mechanism.student-*.json")):
                data = json.loads(path.read_text(encoding="utf-8"))
                cfg = data["distillation"]
                if (data["dataset"], cfg["ipc"], cfg["method"], data["artifact_sha256"]) != (
                    "cifar100", 30, method, digest
                ):
                    raise ValueError(f"Diagnostic does not match the study canvases in {path}")
                counts, n = data["margin_bin_counts"], data["samples"]
                if (data["margin_cutpoints"] != CUTS or n < 1 or len(counts) != 6
                    or any(type(v) is not int or v < 0 for v in counts) or sum(counts) != n
                    or data["test_split"]["samples"] != n):
                    raise ValueError(f"Invalid robust-margin bins or sample count in {path}")
                if split is not None and data["test_split"] != split:
                    raise ValueError(f"Test splits differ across the Figure 5 diagnostics: {path}")
                split = data["test_split"]
                key = (data["distillation_seed"], data["eval_seed"], data["reference_sha256"])
                if key in records:
                    raise ValueError(f"Repeated evaluation student in {path}")
                records[key] = [100 * value / n for value in counts]
            if len(records) != 2:
                raise ValueError(f"Provide mechanism.student-0.json and mechanism.student-1.json for {folder}")
            arms[method] = records
        if arms["c2r"].keys() != arms["c2rpp"].keys():
            raise ValueError(f"Robust-margin diagnostics use different reference or seed pairs under {base}")
        for method, records in arms.items():
            runs[method].append([mean(column) for column in zip(*records.values())])
    return {method: [mean(column) for column in zip(*values)] for method, values in runs.items()}


def make_plot(plt, panel, data):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(1.74, 1.47))
    fig.subplots_adjust(left=.215, right=.976, bottom=.219, top=.762)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E4E6", linewidth=.4)
    ax.tick_params(direction="out", length=2, width=.5, pad=1.6)
    if panel == "a":
        scans, traces = data
        for method, color in (("relative", COPPER), ("absolute", SLATE)):
            ax.plot(scans, traces[method]["student_loss"], "o-", color=color, lw=1, ms=2.8)
            ax.plot(scans, traces[method]["reference_loss"], "o--", color=color, lw=1, ms=2.8,
                    markerfacecolor="white", markeredgewidth=.7)
        ax.set(xticks=scans, xlabel="Completed scans", ylabel="Mean loss (nats)")
        ax.set_ylim(bottom=0)
        handles = [Patch(color=COPPER, label="Pairwise"), Patch(color=SLATE, label="Absolute"),
                   Line2D([], [], color=INK, marker="o", ms=2.7, label="Student"),
                   Line2D([], [], color=INK, marker="o", ms=2.7, ls="--", mfc="white", label="Reference")]
        fig.legend(handles=handles, loc="upper center", ncol=2, columnspacing=1.3, handlelength=1.5)
    else:
        bins = range(1, 7)
        for method, label, color, offset in (("c2r", "C²R", SLATE, -.18), ("c2rpp", "C²R++", COPPER, .18)):
            ax.bar([b + offset for b in bins], data[method], width=.32, color=color, label=label,
                   edgecolor=INK, linewidth=.4)
        ax.set(xlim=(.45, 6.55), xticks=list(bins), xlabel="PGD margin bin", ylabel="Test examples (%)")
        fig.legend(loc="upper center", ncol=2, columnspacing=1.3, handlelength=1.25)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Study output root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--panel", choices=("a", "b", "both"), default="both")
    args = parser.parse_args(argv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Figure 5 requires matplotlib. Install c2rpp[plots].") from exc
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 7.1, "pdf.fonttype": 42, "axes.linewidth": .5, "axes.labelpad": 2,
                         "legend.fontsize": 6.6, "legend.frameon": False, "legend.labelspacing": .2,
                         "axes.spines.top": False, "axes.spines.right": False}):
        for panel, name, read in (("a", "rrm_loss_trajectories", loss_traces),
                                  ("b", "rrm_margin_distribution", margin_shares)):
            if args.panel in (panel, "both"):
                fig = make_plot(plt, panel, read(args.runs))
                try:
                    save_atomic(args.output_dir / (name + ".pdf"), lambda path: fig.savefig(path, format="pdf"))
                finally:
                    plt.close(fig)


if __name__ == "__main__":
    main()
