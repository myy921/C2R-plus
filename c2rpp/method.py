"""Paper implementation of C²R and C²R++.

All attacks and canvas parameters are in raw [0,1] RGB space. Models consume
normalized tensors. The generator provides both logits and its shared embedding
via forward_with_features(); students and the reference need only forward().
"""

import math
from contextlib import contextmanager
from time import perf_counter

import torch
import torch.nn.functional as F

from .bank import (class_images, decode, decode_views, fit_stage_student, measure_stage_zero,
                   normalize, query_estimation_error, raw_views, stage_targets, update_class)
from .seeds import derive_seed


DEFAULTS = {
    "method": "c2rpp", "matching": "relative", "bank_mode": "refreshed",
    "seed": 0, "stages": 3, "cycles": 10, "student_epochs": 100,
    "batch_size": 256, "ccr_batch_size": 128, "queries": 32,
    "rrm_lr": 0.01, "anchor_weight": 0.1, "model_lr": 0.01,
    "student_lr": 0.01, "student_momentum": 0.9, "student_weight_decay": 5e-4,
    "canvas_momentum": 0.5, "lr_drop_epoch": 15, "temperature": 0.1,
    "queue_capacity": 256, "negatives": 32, "projection_dim": 32,
    "attack_steps": 10, "attack_epsilon": 8 / 255, "attack_alpha": 2 / 255,
    "attack_beta": 2.0, "attack_candidates": 3, "diagnostics": False,
    "time_budget_seconds": None,
}


def _generator(seed, stream, index=0):
    return torch.Generator().manual_seed(derive_seed(seed, stream, index))


def _model(factory, seed, device):
    # Separate model initialization from data permutations and real queries.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return factory().to(device)


@contextmanager
def _timed(totals, phase, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    try:
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        totals[phase] += perf_counter() - start


def _check(cfg):
    if "heldout_queries" in cfg:
        raise ValueError("The query diagnostic uses all disjoint remaining class examples; remove heldout_queries.")
    if cfg["method"] not in ("c2r", "c2rpp", "c2r-kd", "learner-only"):
        raise ValueError("method must be c2r, c2rpp, c2r-kd or learner-only")
    if (cfg["matching"] not in ("relative", "absolute", "anchor-only", "reference-pairs", "mean-pairs")
            or cfg["bank_mode"] not in ("refreshed", "static", "latest", "window")):
        raise ValueError("Unknown matching objective or bank mode")
    budget = cfg["time_budget_seconds"]
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("time_budget_seconds must be finite and positive")
    positive = ("ipc", "stages", "cycles", "student_epochs", "batch_size", "ccr_batch_size",
                "queries", "queue_capacity", "negatives", "projection_dim", "attack_steps",
                "attack_candidates", "lr_drop_epoch")
    if any(not isinstance(cfg[key], int) or cfg[key] < 1 for key in positive):
        raise ValueError(f"Positive integer parameters required for {positive}")
    if not 0 <= cfg["eta"] <= 1 or cfg["temperature"] <= 0:
        raise ValueError("eta must be in [0,1] and temperature must be positive")
    if len(cfg["mean"]) != 3 or len(cfg["std"]) != 3 or any(s <= 0 for s in cfg["std"]):
        raise ValueError("Use three RGB channel means and three positive standard deviations")
    if cfg["attack_epsilon"] < 0 or cfg["attack_alpha"] <= 0 or cfg["attack_beta"] <= 1:
        raise ValueError("Require nonnegative PGD radius, positive step and beta > 1")
    if min(cfg["rrm_lr"], cfg["anchor_weight"], cfg["canvas_lr"], cfg["model_lr"]) < 0:
        raise ValueError("Loss weights and learning rates must be nonnegative")


def _tile(images, labels, cfg, device):
    unique = labels.unique(sorted=True)
    if len(unique) < 2 or not torch.equal(unique, torch.arange(len(unique))):
        raise ValueError("Use contiguous class indices starting at zero, with at least two classes.")
    groups = [torch.where(labels == c)[0] for c in unique]
    ipc = cfg["ipc"]
    rng = _generator(cfg["seed"], "canvas-initialization")
    canvases = []
    source_ids = []
    for c, indices in enumerate(groups):
        if len(indices) < 4 * ipc:
            raise ValueError(f"Class {c} needs at least {4 * ipc} distinct images for IPC={ipc}")
        ids = indices[torch.randperm(len(indices), generator=rng)[:4 * ipc]]
        source_ids.append(ids)
        group = class_images(images, ids).to(device)
        _, channels, h, w = group.shape
        if channels != 3 or h % 2 or w % 2 or not group.is_floating_point():
            raise ValueError("Expected floating-point RGB images with even spatial dimensions.")
        if not torch.isfinite(group).all() or group.min() < 0 or group.max() > 1:
            raise ValueError("Training images must be finite, unnormalized RGB values in [0,1].")
        small = F.interpolate(group, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
        blocks = small.reshape(ipc, 2, 2, channels, h // 2, w // 2)
        canvases.append(blocks.permute(0, 3, 1, 4, 2, 5).reshape(ipc, channels, h, w))
    return torch.stack(canvases), groups, source_ids


class NegativeQueue:
    """Per-class FIFO embeddings and lightweight, fixed projected retrieval keys."""

    def __init__(self, classes, cfg, device):
        self.capacity = cfg["queue_capacity"]
        self.topk = cfg["negatives"]
        self.dimension = cfg["projection_dim"]
        self.seed = cfg["seed"]
        self.classes = classes
        self.device = device
        self.cursor = [0] * classes
        self.features = None

    def _allocate(self, dim, dtype):
        size = self.classes * self.capacity
        self.features = torch.zeros(size, dim, device=self.device, dtype=dtype)
        self.keys = torch.zeros(size, self.dimension, device=self.device, dtype=dtype)
        self.valid = torch.zeros(size, dtype=torch.bool, device=self.device)
        self.classes_at = torch.arange(self.classes, device=self.device).repeat_interleave(self.capacity)
        self.projection = torch.randn(dim, self.dimension, generator=_generator(self.seed, "crl-projection"))
        self.projection = self.projection.to(device=self.device, dtype=dtype) / math.sqrt(self.dimension)

    def negatives(self, features, labels, count):
        if self.features is None:
            self._allocate(features.shape[1], features.dtype)
        with torch.no_grad():
            keys = F.normalize(features.detach() @ self.projection, dim=1)
            query = keys[:count]
            current_scores = (query @ keys.T).masked_fill(labels[:count, None] == labels, -torch.inf)
            eligible = self.valid & (labels[:count, None] != self.classes_at)
            past_scores = (query @ self.keys.T).masked_fill(~eligible, -torch.inf)
            scores = torch.cat((current_scores, past_scores), dim=1)
            top, ids = scores.topk(min(self.topk, scores.shape[1]), dim=1)
            valid = top.isfinite()
            live = (ids < len(features)) & valid
            old = (ids >= len(features)) & valid
        picked = features.new_zeros((*ids.shape, features.shape[1]))
        picked[live] = features[ids[live]]
        picked[old] = self.features[ids[old] - len(features)]
        return (features[:count, None] * picked).sum(-1).masked_fill(~valid, -torch.inf), keys

    @torch.no_grad()
    def push(self, features, keys, labels):
        for c in labels.unique().tolist():
            idx = (labels == c).nonzero().flatten()[-self.capacity:]
            size = len(idx)
            positions = torch.arange(size, device=labels.device)
            slots = c * self.capacity + (positions + self.cursor[c]) % self.capacity
            self.features[slots] = features[idx].detach()
            self.keys[slots] = keys[idx]
            self.valid[slots] = True
            self.cursor[c] = (self.cursor[c] + size) % self.capacity


def _crl(embeddings, labels, queue, temperature):
    """Eq. (13) with all batch positives and the retrieved hard-negative set.

    For each clean anchor, N_k is the top-k projected-key matches among
    other-class views in the batch and the FIFO queue. The denominator uses
    full-embedding similarities over P(i) and N_k.
    """
    features = F.normalize(embeddings.flatten(1), dim=1)
    n = len(labels)
    both_labels = labels.repeat(2)
    neg, keys = queue.negatives(features, both_labels, n)
    neg = neg / temperature
    total = features.new_zeros(())
    for c in labels.unique():
        ix = (labels == c).nonzero().flatten()
        positive_views = torch.cat((ix, ix + n))
        scores = features[ix] @ features[positive_views].T / temperature
        include = ix[:, None] != positive_views[None, :]
        mean_positive = scores.masked_fill(~include, 0).sum(1) / include.sum(1)
        all_scores = torch.cat((scores.masked_fill(~include, -torch.inf), neg[ix]), dim=1)
        total = total + (all_scores.logsumexp(dim=1) - mean_positive).sum()
    queue.push(features, keys, both_labels)
    return total / n


def _project(raw, delta, epsilon):
    return (raw + delta.clamp(-epsilon, epsilon)).clamp(0, 1) - raw


def _companions(model, raw, y, cached_delta, old_loss, cfg):
    """Warm LS-PGD, with per-example step selection for the cases needing refresh."""
    def logits(images):
        return model(normalize(images, cfg["mean"], cfg["std"]))

    eps = cfg["attack_epsilon"]
    with torch.no_grad():
        delta = _project(raw, cached_delta, eps)
        current = F.cross_entropy(logits(raw + delta), y, reduction="none")
        # Infinity is the initialization sentinel, so the first visit always searches.
        update = current < old_loss
    if update.any():
        x, target, active = raw[update], y[update], delta[update]
        for _ in range(cfg["attack_steps"]):
            # Each LS-PGD step shares one gradient direction across its candidate step sizes.
            active = active.detach().requires_grad_()
            loss = F.cross_entropy(logits(x + active), target, reduction="sum")
            direction, = torch.autograd.grad(loss, active)
            with torch.no_grad():
                direction = direction.sign()
                best_value, best = None, None
                for j in range(cfg["attack_candidates"]):
                    step = cfg["attack_alpha"] * cfg["attack_beta"] ** j
                    candidate = _project(x, active + step * direction, eps)
                    value = F.cross_entropy(logits(x + candidate), target, reduction="none")
                    if best is None:
                        best, best_value = candidate, value
                    else:
                        better = value > best_value
                        best = torch.where(better[:, None, None, None], candidate, best)
                        best_value = torch.maximum(best_value, value)
                active = best
        delta[update] = active
    with torch.no_grad():
        pred = logits(raw + delta)
        margin = pred.gather(1, y[:, None]).squeeze(1) - pred.scatter(1, y[:, None], -torch.inf).amax(1)
        return delta, F.cross_entropy(pred, y, reduction="none"), (1 - margin).clamp_min(0)


class ExampleUpdates:
    def __init__(self, base, residual, model, cfg, kd_teacher=None):
        self.cfg, self.model = cfg, model
        self.kd_teacher = kd_teacher
        classes, self.ipc = base.shape[:2]
        self.base, self.residual = base.flatten(0, 1), residual.flatten(0, 1)
        self.velocity = torch.zeros_like(self.residual)
        self.device = base.device
        self.queue = NegativeQueue(classes, cfg, base.device)
        self.optimizer = torch.optim.SGD(model.parameters(), lr=cfg["model_lr"])
        self.n = len(self.base) * 4
        self.delta = torch.zeros(self.n, *base.shape[2:], device="cpu", dtype=base.dtype)
        self.loss_cache = torch.full((self.n,), float("inf"), device="cpu", dtype=base.dtype)

    def run(self, epoch):
        cfg, model = self.cfg, self.model
        scores = torch.empty(self.n, dtype=self.base.dtype, device="cpu")
        model.eval()
        for batch in torch.arange(self.n).split(cfg["ccr_batch_size"]):
            ids = batch.to(self.device)
            parents, local = torch.unique(ids // 4, return_inverse=True)
            raw = raw_views((self.base[parents] + self.residual[parents]).clamp(0, 1), local * 4 + ids % 4)
            delta, current, hinge = _companions(model, raw, ids // (4 * self.ipc),
                                                self.delta[batch].to(self.device),
                                                self.loss_cache[batch].to(self.device), cfg)
            self.delta[batch], self.loss_cache[batch], scores[batch] = delta.cpu(), current.cpu(), hinge.cpu()
        multiplier = 0.1 if epoch >= cfg["lr_drop_epoch"] else 1.0
        self.optimizer.param_groups[0]["lr"] = cfg["model_lr"] * multiplier
        model.train()
        for batch in scores.argsort(descending=True, stable=True).split(cfg["ccr_batch_size"]):
            ids = batch.to(self.device)
            y = ids // (4 * self.ipc)
            parents, local = torch.unique(ids // 4, return_inverse=True)
            offset = self.residual[parents].detach().requires_grad_(True)
            raw = raw_views((self.base[parents] + offset).clamp(0, 1), local * 4 + ids % 4)
            adv = (raw + self.delta[batch].to(self.device)).clamp(0, 1)
            x = normalize(torch.cat((raw, adv)), cfg["mean"], cfg["std"])
            logits, features = model.forward_with_features(x)
            classification = F.cross_entropy(logits[:len(y)], y)
            contrast = _crl(features, y, self.queue, cfg["temperature"])
            loss = (1 - cfg["eta"]) * classification + cfg["eta"] * contrast
            if self.kd_teacher is not None:
                # Table VI's direct KD control uses the frozen reference as a
                # soft-label target on clean views. Temperature and weight are 1.
                with torch.no_grad():
                    soft_labels = self.kd_teacher(x[:len(y)]).softmax(dim=1)
                loss = loss + F.kl_div(logits[:len(y)].log_softmax(dim=1), soft_labels, reduction="batchmean")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            with torch.no_grad():
                velocity = cfg["canvas_momentum"] * self.velocity[parents] + offset.grad
                self.velocity[parents] = velocity
                self.residual[parents] -= cfg["canvas_lr"] * multiplier * velocity


def distill(real_images, real_labels, model_factory, reference, config, device):
    """Optimize C x IPC canvases from real training images, returning CPU artifacts.

    model_factory must create a fresh CPU classifier. reference is a pretrained
    classifier on normalized inputs, used for learner feedback or the direct KD control.
    """
    cfg = {**DEFAULTS, **config}
    device = torch.device(device)
    labels = torch.as_tensor(real_labels, dtype=torch.long, device="cpu")
    if len(real_images) != len(labels) or labels.ndim != 1 or len(labels) == 0:
        raise ValueError("Supply one label per training image.")
    cfg.setdefault("eta", 0.6 if cfg["ipc"] == 50 else 0.4)
    cfg.setdefault("canvas_lr", 0.2 if real_images[0].shape[-1] == 32 else 0.1)
    _check(cfg)
    full = cfg["method"] in ("c2rpp", "learner-only")
    direct_kd = cfg["method"] == "c2r-kd"
    if (full or direct_kd) and reference is None:
        raise ValueError("A reference is required for learner feedback or direct KD.")
    totals = dict.fromkeys(("initialization", "student", "targets", "ccr", "rrm", "diagnostics"), 0.0)
    diagnostics = {"first_stage_scans": [], "first_stage_trajectory": [], "query_estimation": []}
    previous_selected = selected_total = completed_cycles = 0
    capture = full and cfg["diagnostics"]
    budget = cfg["time_budget_seconds"]
    reached_budget = False
    with _timed(totals, "initialization", device):
        base, groups, source_ids = _tile(real_images, labels, cfg, device)
        residual = torch.zeros_like(base)
        if full or direct_kd:
            reference = reference.to(device).eval().requires_grad_(False)
        example = None
        if cfg["method"] != "learner-only":
            model = _model(model_factory, derive_seed(cfg["seed"], "generating-model"), device)
            example = ExampleUpdates(base, residual, model, cfg, reference if direct_kd else None)
        if full:
            models, model_ids = [reference], [0]
            # Each leaf shares its slice of the live residual storage with C²R SGD.
            offsets = [torch.nn.Parameter(v.detach()) for v in residual.unbind()]
            adam = [torch.optim.Adam([offset], lr=cfg["rrm_lr"]) for offset in offsets]
    for stage in range(cfg["stages"]):
        if full:
            with _timed(totals, "student", device):
                current = base if cfg["bank_mode"] == "static" else (base + residual).clamp(0, 1)
                student = _model(model_factory, derive_seed(cfg["seed"], "stage-student-init", stage), device)
                order = _generator(cfg["seed"], "stage-student-shuffle", stage)
                models.append(fit_stage_student(student, current, cfg, order))
                model_ids.append(stage + 1)
                if cfg["bank_mode"] in ("latest", "window"):
                    retained = 1 if cfg["bank_mode"] == "latest" else 2
                    del models[1:-retained]
                    del model_ids[1:-retained]
                del current
            with _timed(totals, "targets", device):
                targets, sampled, query_losses = stage_targets(
                    models, real_images, groups, cfg, _generator(cfg["seed"], "real-queries", stage), device)
            if capture and stage == 0:
                with _timed(totals, "diagnostics", device):
                    estimate, sampling = query_estimation_error(
                        models[:2], real_images, groups, source_ids, sampled, query_losses, cfg, device)
                    diagnostics.update(query_estimation=estimate, query_sampling=sampling)
            if capture and stage == 0:
                with _timed(totals, "diagnostics", device):
                    diagnostics["first_stage_trajectory"].append(measure_stage_zero(models, base, residual, cfg, 0))
        for cycle in range(cfg["cycles"]):
            if example is not None:
                with _timed(totals, "ccr", device):
                    example.run(stage * cfg["cycles"] + cycle)
            if full:
                with _timed(totals, "rrm", device):
                    record = {"scan": cycle + 1, "anchor_losses": [], "matching_losses": [], "learner_pairs": []}
                    record_terms = capture and stage == 0 and cycle + 1 in (1, 10)
                    for c in range(len(groups)):
                        anchor, term, pair = update_class(models, targets[c], base[c], offsets[c], adam[c], c, cfg)
                        if record_terms:
                            record["anchor_losses"].append(anchor)
                            record["matching_losses"].append(term)
                            record["learner_pairs"].append(pair)
                        if capture and stage > 0 and len(pair) == 2:
                            previous_selected += any(0 < model_ids[i] < stage + 1 for i in pair)
                            selected_total += 1
                    if record_terms:
                        diagnostics["first_stage_scans"].append(record)
                if capture and stage == 0:
                    with _timed(totals, "diagnostics", device):
                        diagnostics["first_stage_trajectory"].append(
                            measure_stage_zero(models, base, residual, cfg, cycle + 1))
            completed_cycles += 1
            if budget is not None and sum(v for k, v in totals.items() if k != "diagnostics") >= budget:
                reached_budget = True
                break
        if reached_budget:
            break
    if capture:
        with _timed(totals, "diagnostics", device):
            diagnostics["historical_pairs"] = {"selected": previous_selected, "total": selected_total}
    return {"canvases": (base + residual).clamp(0, 1).detach().cpu(),
            "labels": torch.arange(len(groups))[:, None].repeat(1, cfg["ipc"]),
            "completed_cycles": completed_cycles, "time_budget_seconds": budget,
            "timing_seconds": totals, "diagnostics": diagnostics}
