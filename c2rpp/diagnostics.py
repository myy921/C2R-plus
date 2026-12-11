"""Evaluate the held-out model diagnostics of Sec. VI-E from saved checkpoints."""

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .attacks import AttackCase, build_attack
from .cli import CanvasViews, check_artifact, loader, save_json
from .data import DataSplits, dataset_spec, file_digest
from .evaluation import _PixelModel
from .models import make_model
from .seeds import derive_seed


def load_learner(path, data, spec, device, kinds):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("kind") not in kinds:
        raise ValueError(f"Expected {kinds} in {path}")
    arch = checkpoint["architecture"]
    check_artifact(checkpoint, checkpoint["kind"], spec, arch, data.get("test").classes)
    model = make_model(arch, spec.num_classes, spec.image_size)
    model.load_state_dict(checkpoint["state"])
    model.to(device).eval().requires_grad_(False)
    return model, checkpoint


class LinearCKA:
    """Centered linear CKA accumulated over all examples, independent of minibatches."""

    def __init__(self):
        self.n = 0

    def update(self, x, y):
        x = x.detach().flatten(1).double().cpu()
        y = y.detach().flatten(1).double().cpu()
        if len(x) != len(y):
            raise ValueError("CKA inputs need the same examples")
        if not self.n:
            self.sx, self.sy = x.sum(0), y.sum(0)
            self.xx, self.xy, self.yy = x.T @ x, x.T @ y, y.T @ y
        else:
            self.sx += x.sum(0)
            self.sy += y.sum(0)
            self.xx.addmm_(x.T, x)
            self.xy.addmm_(x.T, y)
            self.yy.addmm_(y.T, y)
        self.n += len(x)

    def value(self):
        if not self.n:
            raise ValueError("CKA requires a nonempty evaluation set")
        xy = self.xy - torch.outer(self.sx, self.sy) / self.n
        xx = self.xx - torch.outer(self.sx, self.sx) / self.n
        yy = self.yy - torch.outer(self.sy, self.sy) / self.n
        denom = torch.linalg.vector_norm(xx) * torch.linalg.vector_norm(yy)
        return float(xy.square().sum() / denom) if denom > 0 else None


def compare_student(student, reference, batches, spec, cfg, device, eval_seed):
    """Margin of the attacked student; CKA and per-image CE-gradient cosine on clean real data."""
    wrapped = _PixelModel(student, spec.mean, spec.std).to(device).eval()
    runner = build_attack(AttackCase("pgd", 2, "pgd@2/255"), wrapped, cfg, device)
    cuts = torch.tensor([-2, -.5, 0, .5, 2], device=device)
    bins = torch.zeros(6, dtype=torch.long)
    cka, cos_sum, count = LinearCKA(), 0.0, 0
    for i, (x, y) in enumerate(batches):
        x, y = x.to(device), y.to(device)
        seed = derive_seed(eval_seed, "attack:pgd@2/255", i)
        torch.manual_seed(seed)
        adv = runner(x, y, seed)
        with torch.no_grad():
            scores = wrapped(adv)
            rival = scores.masked_fill(F.one_hot(y, spec.num_classes).bool(), -torch.inf).amax(1)
            margin = scores.gather(1, y[:, None]).flatten() - rival
            bins += torch.bincount(torch.bucketize(margin, cuts, right=False), minlength=6).cpu()
        x = x.detach().requires_grad_(True)
        normalized = (x - wrapped.mean) / wrapped.std
        logits, features = student.forward_with_features(normalized)
        ref_logits, ref_features = reference.forward_with_features(normalized)
        gradient, = torch.autograd.grad(F.cross_entropy(logits, y, reduction="sum"), x, retain_graph=True)
        ref_gradient, = torch.autograd.grad(F.cross_entropy(ref_logits, y, reduction="sum"), x)
        cos_sum += F.cosine_similarity(gradient.flatten(1), ref_gradient.flatten(1)).double().sum().item()
        cka.update(features, ref_features)
        count += len(y)
    if not count:
        raise ValueError("Empty test split")
    return {"samples": count, "margin_cutpoints": cuts.tolist(), "margin_bin_counts": bins.tolist(),
            "nonpositive_margin_pct": 100 * int(bins[:3].sum()) / count,
            "linear_cka": cka.value(), "input_gradient_cosine": cos_sum / count}


@torch.no_grad()
def class_losses(model, batches, spec, device):
    wrapper = _PixelModel(model, spec.mean, spec.std).to(device).eval()
    totals = torch.zeros(spec.num_classes, dtype=torch.double)
    counts = torch.zeros(spec.num_classes, dtype=torch.long)
    for x, y in batches:
        losses = F.cross_entropy(wrapper(x.to(device)), y.to(device), reduction="none")
        totals.scatter_add_(0, y.cpu(), losses.detach().cpu().double())
        counts += torch.bincount(y.cpu(), minlength=spec.num_classes)
    if (counts == 0).any():
        raise ValueError("Real and synthetic sets must represent every class")
    return totals / counts


def classwise_tau_b(real, synthetic):
    """Kendall tau-b on learner pairs separately per class, accounting for ties."""
    if real.ndim != 2 or real.shape != synthetic.shape or real.shape[0] < 2:
        raise ValueError("Expected matched [learners, classes] loss matrices")
    i, j = torch.triu_indices(real.shape[0], real.shape[0], offset=1, device=real.device)
    x, y = (real[i] - real[j]).sign(), (synthetic[i] - synthetic[j]).sign()
    denom = (x.ne(0).sum(0).double() * y.ne(0).sum(0)).sqrt()
    tau = (x * y).sum(0) / denom
    valid = torch.isfinite(tau)
    return {"mean_tau_b": float(tau[valid].mean()) if valid.any() else None,
            "defined_classes": int(valid.sum()), "total_classes": len(tau),
            "class_tau_b": [v if math.isfinite(v) else None for v in tau.tolist()]}


def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canvases", type=Path, required=True)
    p.add_argument("--student", type=Path, required=True, help="Checkpoint saved by evaluate --save-students")
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--heldout", type=Path, nargs="+", help="The 20 independent models excluded from distillation")
    p.add_argument("--heldout-only", action="store_true", help="Calculate only the classwise ranking diagnostic")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    return p


def run(args, data=None):
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    canvases = torch.load(args.canvases, map_location="cpu", weights_only=True)
    spec = dataset_spec(canvases["dataset"])
    if data is None:
        data = DataSplits(spec.name, args.data_root, protocol="convnet")
    test = data.get("test")
    check_artifact(canvases, "canvases", spec, "convnet", test.classes)
    student, s = load_learner(args.student, data, spec, device, ("evaluation-student",))
    reference, r = load_learner(args.reference, data, spec, device, ("reference",))
    digest, ref_digest = file_digest(args.canvases), file_digest(args.reference)
    if s.get("artifact_sha256") != digest:
        raise ValueError("Evaluation student was not trained on the supplied canvases")
    if canvases.get("reference_sha256") not in (None, ref_digest):
        raise ValueError("Reference differs from the one used during image generation")
    fingerprint = data.fingerprints(("test",))["test"]
    if s["data_splits"]["test"] != fingerprint:
        raise ValueError("Evaluation student's test split differs from the supplied test split")
    reference_training = r.get("data_splits", {}).get("train")
    if reference_training is not None and canvases["data_splits"]["train"] != reference_training:
        raise ValueError("Canvas and reference training splits differ")
    batch = s["config"].get("test_batch_size", s["config"]["batch_size"])
    real = loader(test, batch, args.workers, s["eval_seed"], False)
    synthetic = loader(CanvasViews(canvases), batch, args.workers, s["eval_seed"], False)
    if args.heldout_only and not args.heldout:
        raise ValueError("--heldout-only requires the 20 independent checkpoints")
    result = {} if args.heldout_only else compare_student(
        student, reference, real, spec, s["config"], device, s["eval_seed"])
    result.update(dataset=spec.name, eval_seed=s["eval_seed"], distillation=canvases["config"],
                  distillation_seed=canvases["seed"], artifact_sha256=digest,
                  reference_sha256=ref_digest, reference_source=r.get("reference_source"),
                  student_sha256=file_digest(args.student), test_split=fingerprint)
    if args.heldout:
        if len(args.heldout) != 20:
            raise ValueError("--heldout requires the 20 models in the paper protocol")
        digests = [file_digest(path) for path in args.heldout]
        if len(set(digests)) != 20 or ref_digest in digests:
            raise ValueError("Held-out checkpoints must be distinct and exclude the bank reference")
        real_means, syn_means = [], []
        for path in args.heldout:
            model, _ = load_learner(path, data, spec, device, ("evaluation-student", "reference"))
            real_means.append(class_losses(model, real, spec, device))
            syn_means.append(class_losses(model, synthetic, spec, device))
        result["heldout"] = dict(checkpoint_sha256=digests,
                                 **classwise_tau_b(torch.stack(real_means), torch.stack(syn_means)))
    save_json(args.output, result, exclusive=True)


def main(argv=None):
    run(argument_parser().parse_args(argv))


if __name__ == "__main__":
    main()
