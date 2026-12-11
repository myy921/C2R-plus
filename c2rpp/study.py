"""Print or execute the experiment matrix in the manuscript."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex

from .cli import argument_parser, data_for_run, required_splits, run, save_json
from .data import SUBSETS, file_digest
from . import diagnostics


def implementation_digest():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    files = sorted(root.glob("*.py")) + sorted((root / "presets").glob("*.json"))
    for file in files:
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(file_digest(file)))
    return digest.hexdigest()


LOW = {d: (1, 5, 10, 30, 50) for d in ("cifar10", "cifar100", "tinyimagenet")}
HIGH = {name: (1, 10, 50) for name in SUBSETS}
ABLATIONS = {d: (30,) for d in ("cifar100", "tinyimagenet")}
PAIRED = ("c2r", "c2rpp")
TRANSFER_MODELS = ("convnet", "resnet18", "vgg11", "alexnet", "vit-tiny")

# Only changed settings are listed; canonical arms reuse the same canvases across studies.
VARIANTS = {
    "c2r": ["--method", "c2r"],
    "c2rpp": [],
    "learner-only": ["--method", "learner-only"],
    "anchor-only": ["--matching", "anchor-only"],
    "gap-only": ["--set", "anchor_weight=0"],
    "absolute-static": ["--matching", "absolute", "--bank-mode", "static"],
    "relative-static": ["--bank-mode", "static"],
    "absolute-refreshed": ["--matching", "absolute"],
    "reference-pairs": ["--matching", "reference-pairs"],
    "mean-pairs": ["--matching", "mean-pairs"],
    "c2r-kd": ["--method", "c2r-kd"],
    "latest": ["--bank-mode", "latest"],
    "window": ["--bank-mode", "window"],
    "rrm-zero": ["--rrm-lr", "0"],
    # Sensitivity diagnostics are full C2R++ runs.  Each lambda and Q value is
    # applied during distillation rather than reconstructed after the fact.
    "sensitivity-default": ["--diagnostics"],
    "lambda-0": ["--set", "anchor_weight=0", "--diagnostics"],
    "lambda-0.03": ["--set", "anchor_weight=0.03", "--diagnostics"],
    "lambda-0.3": ["--set", "anchor_weight=0.3", "--diagnostics"],
    "queries-8": ["--set", "queries=8", "--diagnostics"],
    "queries-16": ["--set", "queries=16", "--diagnostics"],
    "pairwise-analysis": ["--diagnostics"],
    "absolute-analysis": ["--matching", "absolute", "--diagnostics"],
    "c2r-51epochs": ["--method", "c2r", "--set", "stages=3", "--set", "cycles=17"],
    "c2rpp-8.7min": ["--set", "time_budget_seconds=522"],
    "ref-clean": [], "ref-weak": [], "ref-short": [],
}
for stages in (1, 2, 5):
    VARIANTS[f"stages-{stages}"] = ["--set", f"stages={stages}", "--set", f"cycles={30 // stages}"]
for key, values in (("student_epochs", (50, 200)), ("rrm_lr", (.003, .03)),
                    ("anchor_weight", (.3,)), ("queries", (8, 64))):
    for value in values:
        VARIANTS.setdefault(f"{key}-{value}", ["--set", f"{key}={value}"])

REFERENCE_CONTROLS = {"ref-clean": ["--reference-kind", "clean"],
                      "ref-weak": ["--set", "reference_eps=2"],
                      "ref-short": ["--set", "reference_epochs=5"]}

SUITES = {
    "smoke": ({"smoke": (1,)}, ("c2rpp",), "convnet", 1),
    "lowres": (LOW, PAIRED, "convnet", 5),
    "highres": (HIGH, PAIRED, "convnet", 5),
    "stronger-attacks": ({d: (10, 50) for d in LOW}, PAIRED, "convnet", 5),
    "components": ({"cifar10": (10,), "cifar100": (30, 50), "tinyimagenet": (30, 50)},
                   ("c2r", "anchor-only", "gap-only", "absolute-static", "relative-static",
                    "absolute-refreshed", "reference-pairs", "mean-pairs", "c2rpp"), "convnet", 5),
    "reference-controls": (ABLATIONS, ("c2r", "anchor-only", "c2r-kd", *REFERENCE_CONTROLS, "c2rpp"),
                           "convnet", 5),
    "sensitivity": (ABLATIONS, ("c2rpp", "rrm-zero", "sensitivity-default",
                               "lambda-0", "lambda-0.03", "lambda-0.3",
                               "queries-8", "queries-16", "relative-static", "latest", "window", "stages-1",
                               "stages-2", "stages-5", "student_epochs-50", "student_epochs-200",
                               "c2r", "rrm_lr-0.003", "rrm_lr-0.03", "gap-only",
                               "anchor_weight-0.3", "queries-64"), "convnet", 5),
    "transfer": ({d: (10, 50) for d in ABLATIONS}, PAIRED, "convnet", 5),
    "generalization": ({d: (10, 50) for d in ("tinyimagenet", "imagenette")},
                       (*PAIRED, "full-data"), "resnet18", 5),
    "analysis": ({"cifar100": (30,)}, ("c2r", "pairwise-analysis", "absolute-analysis"), "convnet", 5),
    "efficiency": ({d: (30, 50) for d in ABLATIONS}, PAIRED, "convnet", 5),
    "equal-time": ({"cifar100": (30,)}, (*PAIRED, "c2r-51epochs", "c2rpp-8.7min"), "convnet", 5),
    # `gallery` is the paper's full method.  Keep the ablation available under
    # an explicit name so that its images cannot be mistaken for C2R++ output.
    "gallery": ({d: (50,) for d in ABLATIONS}, ("c2rpp",), "convnet", 1),
    "gallery-learner-only": ({d: (50,) for d in ABLATIONS}, ("learner-only",), "convnet", 1),
    # Retained for readers with older evaluation scripts.
    "drop-rate": ({d: ({**LOW, **HIGH})[d] for d in ("cifar10", "cifar100", "tinyimagenet", "imagenette")},
                  (*PAIRED, "full-data"), "convnet", 5),
}


def grid(suite):
    return SUITES[suite]


def saved_students(output):
    record = json.loads(output.read_text(encoding="utf-8"))
    hashes = {}
    for student in record["students"]:
        path = Path(student["checkpoint"])
        if path.name != str(path) or not (output.parent / path).is_file():
            raise ValueError(f"Missing student checkpoint for {output}: {path}")
        hashes[path.name] = file_digest(output.parent / path)
    return hashes


def evaluation_arms(suite):
    pgd = ["--attacks", "pgd", "--radii", "2"]
    if suite == "analysis":
        return [("analysis", [*pgd, "--save-students"])]
    if suite == "transfer":
        return [(f"pgd2-{arch}", ["--student-arch", arch, *pgd]) for arch in TRANSFER_MODELS]
    if suite == "stronger-attacks":
        # Table IV(a) takes AutoAttack from the lowres study (Table II).
        return [("stronger", ["--attacks", "pgd100x5", "square", "--radii", "2"])]
    if suite in {"sensitivity", "components", "reference-controls", "drop-rate"}:
        return [("pgd2", pgd)]
    if suite in {"efficiency", "equal-time"}:
        return [("five2", ["--attacks", "fgsm", "pgd", "cw", "vmi", "jitter", "--radii", "2"])]
    return [("", [])]


def jobs(args):
    settings, methods, arch, runs = grid(args.suite)
    if args.dataset:
        if args.dataset not in settings:
            raise ValueError("Dataset is outside the selected study")
        settings = {args.dataset: settings[args.dataset]}
    if args.ipc is not None and not any(args.ipc in v for v in settings.values()):
        raise ValueError("IPC is outside the selected study")
    seeds = [args.seed] if args.seed is not None else range(runs)
    for data, ipcs in settings.items():
        if args.ipc is not None and args.ipc not in ipcs:
            continue
        selected_ipcs = [args.ipc] if args.ipc is not None else ipcs
        common = ["--dataset", data, "--arch", arch, "--device", args.device, "--workers", str(args.workers),
                  "--data-root", str(args.data_root.resolve())]
        if args.download:
            common.append("--download")
        if args.config:
            common += ["--config", str(args.config.resolve())]
        if args.threads:
            common += ["--threads", str(args.threads)]
        if data == "smoke":
            common += ["--preset", "smoke"]
        dataset_dir = args.runs / data / arch
        ref_files = {"default": dataset_dir / "reference.pt"}
        # One robust reference per dataset/backbone; independent distillation seeds share it.
        yield ["reference", *common, "--seed", "0"], ref_files["default"], []
        for mode in methods:
            if mode in REFERENCE_CONTROLS:
                ref_files[mode] = dataset_dir / f"{mode}.pt"
                yield ["reference", *common, "--seed", "0", *REFERENCE_CONTROLS[mode]], ref_files[mode], []
        for seed in seeds:
            shared = [*common, "--seed", str(seed)]
            base = dataset_dir / f"seed-{seed}"
            for method in methods:
                if method == "full-data":
                    if args.suite == "generalization" or args.full_data_control:
                        tag, extra = evaluation_arms(args.suite)[0]
                        if args.suite == "generalization":
                            extra = ["--attacks", "clean"]
                        name = "full-data" + (f"-{tag}" if tag else "") + ".json"
                        yield ["evaluate", *shared, "--full-data", *extra], base / name, []
                    continue
                for ipc in selected_ipcs:
                    stem = base / f"ipc-{ipc}" / method
                    synth = stem / "canvases.pt"
                    command = ["distill", *shared, "--ipc", str(ipc), *VARIANTS[method]]
                    inputs = []
                    if method not in ("c2r", "c2r-51epochs"):
                        reference = ref_files.get(method, ref_files["default"])
                        command += ["--reference", str(reference)]
                        inputs = [reference]
                    yield command, synth, inputs
                    if method == "absolute-analysis" or args.suite.startswith("gallery"):
                        continue
                    for tag, extra in evaluation_arms(args.suite):
                        name = "evaluation" + (f"-{tag}" if tag else "") + ".json"
                        yield ["evaluate", *shared, "--artifact", str(synth), *extra], stem / name, [synth]
                    if args.suite == "analysis":
                        ref = ref_files["default"]
                        for i in range(2):
                            student = stem / f"evaluation-analysis.student-{i}.pt"
                            cmd = ["diagnose", "--canvases", str(synth), "--student", str(student),
                                   "--reference", str(ref), "--data-root", str(args.data_root.resolve()),
                                   "--device", args.device, "--workers", str(args.workers)]
                            deps = [synth, student, ref]
                            yield cmd, stem / f"mechanism.student-{i}.json", deps
                            if i == 0 and args.heldout:
                                # Rankings compare the canvases; a second evaluation student
                                # for the same distilled set would give identical rankings.
                                models = [path.resolve() for path in args.heldout]
                                yield [*cmd, "--heldout-only", "--heldout", *map(str, models)], stem / "heldout.json", [*deps, *models]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=tuple(SUITES))
    p.add_argument("--dataset")
    p.add_argument("--ipc", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int)
    p.add_argument("--config", type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--full-data-control", action="store_true",
                   help="Train the optional local full-data control for the drop-rate study")
    p.add_argument("--heldout", nargs=20, type=Path, metavar="MODEL",
                   help="20 independent checkpoints for the optional analysis-suite Kendall diagnostic")
    p.add_argument("--execute", action="store_true", help="Run commands; default prints the plan")
    args = p.parse_args(argv)
    if args.full_data_control and args.suite != "drop-rate":
        p.error("--full-data-control applies only to the drop-rate study")
    if args.heldout and args.suite != "analysis":
        p.error("--heldout applies only to the analysis study")
    version = implementation_digest() if args.execute else None
    parser = argument_parser()
    data = None
    for arguments, output, inputs in jobs(args):
        mechanism = arguments[0] == "diagnose"
        arguments = [*arguments, "--output", str(output)]
        module = "c2rpp.diagnostics" if mechanism else "c2rpp"
        if mechanism:
            arguments = arguments[1:]
        if not args.execute:
            print(shlex.join(["python", "-m", module, *arguments]))
            continue
        if mechanism:
            job = diagnostics.argument_parser().parse_args(arguments)
            # The preceding distillation/evaluation jobs initialized this split.
            splits = ("test",)
        else:
            job = parser.parse_args(arguments)
            if data is None or data.name != job.dataset:
                data = data_for_run(job)
            splits = required_splits(job)
        recipe = {"module": module, "command": [arg for arg in arguments if arg != "--download"],
                  "implementation_sha256": version,
                  "data_splits": data.fingerprints(splits),
                  "config_sha256": file_digest(args.config) if args.config else None,
                  "input_sha256": [file_digest(path) for path in inputs]}
        stamp = output.with_suffix(output.suffix + ".recipe.json")
        save_students = getattr(job, "save_students", False)
        if output.is_file():
            if stamp.is_file():
                found = json.loads(stamp.read_text(encoding="utf-8"))
                if (recipe == found.get("recipe") and found.get("output_sha256") == file_digest(output)
                        and (not save_students or saved_students(output) == found.get("student_sha256"))):
                    print("Reusing", output, flush=True)
                    continue
            raise ValueError(f"Existing result has different provenance: {output}. Choose another --runs directory.")
        if mechanism:
            diagnostics.run(job, data)
        else:
            run(job, data)
        provenance = {"recipe": recipe, "output_sha256": file_digest(output)}
        if save_students:
            provenance["student_sha256"] = saved_students(output)
        save_json(stamp, provenance)


if __name__ == "__main__":
    main()

