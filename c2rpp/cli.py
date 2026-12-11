"""Train a reference, distill canvases, or evaluate freshly initialized students."""

import argparse
import json
import os
import platform
import random
import tempfile
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .attacks import attack_cases
from .data import (
    DATASETS, SUBSETS, IMAGENETTE_V2_SIZES, IMAGENETTE_V2_SOURCE, DataSplits, dataset_spec, file_digest,
)
from .evaluation import evaluate, fit_student, train_reference
from .method import distill
from .models import make_model
from .seeds import derive_seed


def read_preset(name):
    return json.loads(files("c2rpp").joinpath("presets", name + ".json").read_text(encoding="utf-8"))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def save_atomic(path, writer, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        writer(temporary)
        if exclusive:
            # Link to the completed file only if the destination is still free.
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, payload, *, exclusive=False):
    save_atomic(path, lambda p: p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8"), exclusive=exclusive)


def save_evaluation_student(output, index, model, meta, seed):
    path = output.with_name(f"{output.stem}.student-{index}.pt")
    checkpoint = dict(meta, kind="evaluation-student", eval_seed=seed,
                      state={k: v.detach().cpu() for k, v in model.state_dict().items()})
    try:
        save_atomic(path, lambda temp: torch.save(checkpoint, temp), exclusive=True)
    except FileExistsError:
        # A previous attempt may have saved this student before its evaluation finished.
        previous = torch.load(path, map_location="cpu", weights_only=True)
        old_state = previous.pop("state")
        if (previous != {k: v for k, v in checkpoint.items() if k != "state"} or
                old_state.keys() != checkpoint["state"].keys() or
                any(not torch.equal(v, old_state[k]) for k, v in checkpoint["state"].items())):
            raise ValueError(f"Conflicting student checkpoint: {path}")
    return path.name


class ImagesOnly:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[int(index)][0]


class CanvasViews(Dataset):
    """Yield raw decoded views to the same trainer/normalizer used for real data."""

    def __init__(self, artifact):
        v, y = artifact["canvases"], artifact["labels"]
        spec = dataset_spec(artifact["dataset"])
        if (v.ndim != 5 or v.shape[:2] != y.shape or v.shape[0] != spec.num_classes
                or tuple(v.shape[2:]) != (3, spec.image_size, spec.image_size)
                or not v.is_floating_point() or not torch.isfinite(v).all()
                or v.min() < 0 or v.max() > 1):
            raise ValueError("Invalid canvas shape, class count or pixel range")
        if y.dtype != torch.long or not torch.equal(y, torch.arange(len(y))[:, None].expand_as(y)):
            raise ValueError("Expected one hard class label per stored canvas in class order")
        self.canvases = v.flatten(0, 1)
        self.labels = y.flatten()

    def __len__(self):
        return len(self.canvases) * 4

    def __getitem__(self, index):
        parent, quadrant = divmod(index, 4)
        canvas = self.canvases[parent]
        h, w = canvas.shape[-2:]
        row, col = divmod(quadrant, 2)
        crop = canvas[:, row*h//2:(row+1)*h//2, col*w//2:(col+1)*w//2]
        from .method import decode_views
        return decode_views(crop[None], (h, w))[0], self.labels[parent]


def loader(dataset, batch_size, workers, seed, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed), persistent_workers=workers > 0)


def options(args):
    cfg = read_preset("paper")
    if args.preset == "smoke":
        cfg.update(read_preset("smoke"))
    extra = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    if not isinstance(extra, dict):
        raise ValueError("Config must be a JSON object")
    for override in args.overrides:
        key, sep, literal = override.partition("=")
        if not key or not sep:
            raise ValueError("--set expects a preset key followed by = and a JSON value")
        extra[key] = json.loads(literal)
    if extra:
        optional = {"reference_milestones", "test_batch_size", "eval_steps",
                    "eval_alpha", "radii", "aa_radii", "attacks", "guard_cw_c", "guard_cw_lr",
                    "guard_cw_steps", "guard_alpha", "guard_eps", "guard_pgd_steps",
                    "guard_mim_steps", "square_queries", "cw_confidence", "canvas_lr", "eta", "a3_budget",
                    "time_budget_seconds"}
        unknown = sorted(extra.keys() - cfg.keys() - optional)
        if unknown:
            raise ValueError(f"Unknown preset keys: {', '.join(unknown)}")
        cfg.update(extra)
    return cfg


def metadata(spec, args, cfg, device, classes, splits):
    return dict(format_version=1, dataset=spec.name, architecture=args.arch, seed=args.seed,
                preset=args.preset, config=cfg, classes=list(classes), data_splits=splits,
                environment={"python": platform.python_version(), "torch": str(torch.__version__),
                             "cuda": torch.version.cuda, "device": str(device),
                             "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})


def check_artifact(payload, kind, spec, arch, classes):
    if (payload.get("format_version") != 1 or payload.get("kind") != kind
            or payload.get("dataset") != spec.name or payload.get("architecture") != arch
            or payload.get("classes") != list(classes)):
        raise ValueError("Artifact kind, dataset, class mapping or architecture does not match this run")
    cfg = payload["config"]
    if list(spec.mean) != list(cfg["mean"]) or list(spec.std) != list(cfg["std"]):
        raise ValueError("Reference or canvas normalization does not match the current data")


def required_splits(args):
    if args.command == "evaluate":
        return ("train", "test") if args.full_data else ("test",)
    return ("train",)


def protocol_for(arch):
    return "guard" if arch == "resnet18" else "convnet"


def data_for_run(args):
    return DataSplits(args.dataset, args.data_root, args.download, protocol=protocol_for(args.arch))


def canvas_training_split(payload, data, test_split):
    """Keep pre-v2 canvases out of the v2 validation set unless their training split matches."""
    training = payload.get("data_splits", {}).get("train")
    if test_split.get("source") != IMAGENETTE_V2_SOURCE:
        return training
    if training and training.get("samples") == IMAGENETTE_V2_SIZES["train"]:
        if training.get("source") == IMAGENETTE_V2_SOURCE:
            return training
        # Older releases recorded the same content hash without a split source.
        if "source" not in training:
            current = data.fingerprints(("train",))["train"]
            if training.get("sha256") == current["sha256"]:
                return current
    raise ValueError("These canvases have no matching ImageNette v2 training split. "
                     "Use canvases distilled on the ImageNette v2 train split.")


def run(args, data=None):
    spec = dataset_spec(args.dataset)
    if (spec.name == "smoke") != (args.preset == "smoke"):
        raise ValueError("Use --dataset smoke and --preset smoke together")
    device = torch.device(args.device if args.device != "auto" else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.workers < 0 or args.seed < 0 or (args.threads is not None and args.threads < 1):
        raise ValueError("Invalid seed, worker count or thread count")
    if args.output.exists():
        raise FileExistsError(f"Output exists: {args.output}. Choose a new destination.")
    if data is None:
        data = data_for_run(args)
    elif spec.name == "imagenette" and data.protocol != protocol_for(args.arch):
        raise ValueError("The supplied ImageNette splits do not match the architecture's evaluation protocol")
    cfg = options(args)
    cfg.update(mean=list(spec.mean), std=list(spec.std), image_size=spec.image_size,
               num_classes=spec.num_classes, seed=args.seed, protocol=protocol_for(args.arch))
    seed_all(args.seed)
    splits = required_splits(args)
    fingerprints = data.fingerprints(splits)
    classes = data.get(splits[0]).classes
    make = lambda: make_model(args.arch, spec.num_classes, spec.image_size)
    meta = metadata(spec, args, cfg, device, classes, fingerprints)
    if args.command == "reference":
        if args.reference_kind == "clean":
            cfg["reference_eps"] = 0
        model = make()
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
            meta.update(reference_source="imported-state-dict", weights_sha256=file_digest(args.weights),
                        class_mapping_split=fingerprints["train"], data_splits={})
        else:
            dataset = loader(data.get("train"), cfg["batch_size"], args.workers, args.seed, True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            train_reference(model, dataset, cfg, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            meta["reference_fit_seconds"] = time.perf_counter() - started
            meta["reference_source"] = "trained"
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        save_atomic(args.output, lambda p: torch.save(dict(meta, kind="reference", state=state), p), exclusive=True)
    elif args.command == "distill":
        train = data.get("train")
        if args.ipc < 1:
            raise ValueError("IPC must be positive")
        cfg.update(ipc=args.ipc, method=args.method, matching=args.matching, bank_mode=args.bank)
        if args.diagnostics:
            cfg["diagnostics"] = True
        if args.rrm_lr is not None:
            cfg["rrm_lr"] = args.rrm_lr
        cfg.setdefault("canvas_lr", 0.2 if spec.image_size == 32 else 0.1)
        cfg.setdefault("eta", 0.6 if args.ipc == 50 else 0.4)
        reference = None
        if args.method != "c2r":
            if not args.reference:
                raise ValueError("Provide a frozen reference with --reference")
            payload = torch.load(args.reference, map_location="cpu", weights_only=True)
            check_artifact(payload, "reference", spec, args.arch, classes)
            reference_train = payload.get("data_splits", {}).get("train")
            if payload.get("reference_source") == "trained":
                expected = dict(fingerprints["train"])
                if reference_train is None and expected.get("source") == IMAGENETTE_V2_SOURCE:
                    raise ValueError("The trained reference has no ImageNette v2 training fingerprint")
                if reference_train is not None:
                    if "source" not in reference_train:
                        expected.pop("source", None)
                    if reference_train != expected:
                        raise ValueError("Reference was trained on a different training split")
            reference = make()
            reference.load_state_dict(payload["state"])
            meta["reference_sha256"] = file_digest(args.reference)
            ref_cfg = payload["config"]
            meta["reference_training"] = {key: ref_cfg.get(key) for key in (
                "reference_eps", "reference_epochs", "reference_steps", "reference_alpha")}
        seed_all(args.seed)
        result = distill(ImagesOnly(train), torch.as_tensor(train.targets), make, reference, cfg, device)
        if args.method == "c2r":
            meta["config"] = {k: v for k, v in cfg.items() if k not in ("matching", "bank_mode", "rrm_lr")}
        save_atomic(args.output, lambda p: torch.save(dict(meta, kind="canvases", **result), p), exclusive=True)
    else:
        test = data.get("test")
        if args.preset == "paper":
            expected = 500 if spec.name in SUBSETS else 10000
            if spec.name == "imagenette" and cfg["protocol"] == "guard":
                expected = IMAGENETTE_V2_SIZES["test"]
            if len(test) != expected:
                raise ValueError(f"{spec.name}: expected {expected} evaluation images, found {len(test)}")
        student_arch = args.student_arch or args.arch
        meta["distillation_architecture"] = args.arch if args.artifact else None
        meta["architecture"] = student_arch
        if args.artifact:
            payload = torch.load(args.artifact, map_location="cpu", weights_only=True)
            check_artifact(payload, "canvases", spec, args.arch, classes)
            training_split = canvas_training_split(payload, data, fingerprints["test"])
            training = CanvasViews(payload)
            if training_split is not None:
                meta["data_splits"]["train"] = training_split
            meta.update(artifact_sha256=file_digest(args.artifact),
                        distillation=payload["config"], timing_seconds=payload.get("timing_seconds", {}),
                        reference_training=payload.get("reference_training"))
        elif args.full_data:
            training = data.get("train")
        elif args.reference_checkpoint:
            if args.students is not None or args.student_arch or args.save_students:
                raise ValueError("Student options do not apply to a fixed reference checkpoint")
            cfg.setdefault("attacks", ["pgd"])
            cfg.setdefault("radii", [2])
        if args.attacks is not None:
            cfg["attacks"] = args.attacks
        if args.radii is not None:
            if args.arch == "resnet18":
                raise ValueError("Use guard_eps in --config to change the ResNet-18 protocol")
            cfg["radii"] = args.radii
        cases = attack_cases(cfg)
        if any(case.name == "a3" for case in cases):
            if spec.name not in ("cifar10", "cifar100", "tinyimagenet"):
                raise ValueError("The Table II A³ protocol supports cifar10, cifar100 and tinyimagenet")
            average_num = cfg.get("a3_budget", 100)
            if type(average_num) is not int or average_num < 1:
                raise ValueError("a3_budget must be a positive integer")
            meta["autoattack"] = dict(method="liu2022-a3", average_num=average_num,
                                      schedule="cifar10" if spec.name == "cifar10" else "cifar100")
        elif any(case.name == "guard-autoattack" for case in cases):
            meta["autoattack"] = dict(method="torchattacks-3.5.1-standard", n_target_classes=9)
        if args.reference_checkpoint:
            payload = torch.load(args.reference_checkpoint, map_location="cpu", weights_only=True)
            check_artifact(payload, "reference", spec, args.arch, classes)
            model = make()
            model.load_state_dict(payload["state"])
            batch_size = cfg.get("test_batch_size", cfg["batch_size"])
            scores = evaluate(model, loader(test, batch_size, args.workers, args.seed, False),
                              {**cfg, "dataset": spec.name}, device)
            meta.update(kind="reference-evaluation", reference_sha256=file_digest(args.reference_checkpoint),
                        reference_source=payload.get("reference_source"), reference_config=payload["config"])
            if payload.get("data_splits", {}).get("train") is not None:
                meta["data_splits"]["train"] = payload["data_splits"]["train"]
            if payload.get("reference_source") == "trained" and "reference_fit_seconds" in payload:
                meta["reference_fit_seconds"] = payload["reference_fit_seconds"]
            save_json(args.output, {**meta, **scores}, exclusive=True)
            print(args.output)
            return
        count = args.students if args.students is not None else (1 if args.arch == "resnet18" else 2)
        if count < 1:
            raise ValueError("At least one evaluation student is required")
        records = []
        for i in range(count):
            student_seed = derive_seed(args.seed, "evaluation-student", i)
            seed_all(student_seed)
            model = make_model(student_arch, spec.num_classes, spec.image_size)
            fit_student(model, loader(training, cfg["batch_size"], args.workers, student_seed, True),
                        cfg, device)
            result = evaluate(model, loader(test, cfg.get("test_batch_size", cfg["batch_size"]),
                                            args.workers, student_seed, False),
                              {**cfg, "seed": student_seed, "dataset": spec.name}, device)
            student = dict(eval_seed=student_seed, **result)
            if args.save_students:
                student["checkpoint"] = save_evaluation_student(args.output, i, model, meta, student_seed)
            records.append(student)
        save_json(args.output, dict(meta, kind="evaluation", full_data=args.full_data, students=records), exclusive=True)
    print(args.output)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("reference", "distill", "evaluate"):
        sub = commands.add_parser(name)
        sub.add_argument("--dataset", required=True, choices=sorted(DATASETS))
        sub.add_argument("--data-root", type=Path, default=Path("data"))
        sub.add_argument("--arch", choices=("convnet", "resnet18"), default="convnet")
        sub.add_argument("--device", default="auto")
        sub.add_argument("--workers", type=int, default=0)
        sub.add_argument("--threads", type=int, help="CPU compute threads")
        sub.add_argument("--download", action="store_true", help="Download CIFAR from torchvision")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--preset", choices=("paper", "smoke"), default="paper")
        sub.add_argument("--config", help="JSON overrides for the named preset")
        sub.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=JSON",
                         help="Override one preset parameter; repeat for multiple parameters")
        if name == "reference":
            sub.add_argument("--reference-kind", choices=("robust", "clean"), default="robust")
            sub.add_argument("--weights", type=Path, help="Import a compatible reference state_dict")
        if name == "distill":
            sub.add_argument("--ipc", type=int, required=True)
            sub.add_argument("--method", choices=("c2rpp", "c2r", "learner-only", "c2r-kd"), default="c2rpp")
            sub.add_argument("--matching", choices=("relative", "absolute", "anchor-only", "reference-pairs",
                                                   "mean-pairs"), default="relative")
            sub.add_argument("--bank", "--bank-mode", choices=("refreshed", "static", "latest", "window"),
                             default="refreshed")
            sub.add_argument("--reference", type=Path)
            sub.add_argument("--rrm-lr", type=float)
            sub.add_argument("--diagnostics", action="store_true")
        if name == "evaluate":
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--artifact", type=Path)
            group.add_argument("--full-data", action="store_true")
            group.add_argument("--reference-checkpoint", type=Path,
                               help="Score a saved reference directly on the real evaluation split")
            sub.add_argument("--students", type=int)
            sub.add_argument("--save-students", action="store_true", help="Save students used for RRM diagnostics")
            sub.add_argument("--student-arch", choices=("convnet", "resnet18", "vgg11", "alexnet", "vit-tiny"),
                             help="Evaluation student; --arch selects the distillation and attack protocol")
            sub.add_argument("--attacks", nargs="*", choices=("clean", "fgsm", "pgd", "pgd100x5", "cw", "vmi",
                                                               "jitter", "autoattack", "square", "mim"))
            sub.add_argument("--radii", nargs="+", type=int, help="ConvNet non-AA radii in units of 1/255")
    return parser


def main(argv=None):
    run(argument_parser().parse_args(argv))

