"""Adversarial image-classification benchmarks on a local pixel-space model.

ConvNet CW uses a projected logit-margin loss at a fixed Linf budget. The
GUARD comparison uses the optimization-based CW attack and specifies c
instead. All integer radii in configuration are in units of 1/255.
"""

from dataclasses import dataclass
from functools import partial

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class AttackCase:
    name: str
    radius: int | None
    key: str


def attack_cases(config):
    protocol = config.get("protocol", "convnet")
    if protocol not in {"convnet", "guard"}:
        raise ValueError("protocol must be 'convnet' or 'guard'")
    standard = ["fgsm", "pgd", "cw", "vmi", "jitter"]
    default = standard + ["autoattack"] if config.get("image_size", 32) < 128 else standard
    allowed = standard + ["autoattack", "pgd100x5", "square"]
    if protocol == "guard":
        default = allowed = ["pgd", "square", "autoattack", "cw", "mim"]
    requested = config.get("attacks", default)
    if isinstance(requested, str):
        requested = [requested]
    cases = []
    for raw_name in requested:
        name = raw_name.lower()
        if name == "clean":
            continue
        if name not in allowed:
            raise ValueError(f"{raw_name!r} is not in the {protocol} protocol: {allowed}")
        if protocol == "guard" and name == "cw":
            c = float(config.get("guard_cw_c", 1e-5))
            if not c > 0:
                raise ValueError("guard_cw_c must be positive")
            cases.append(AttackCase(name, None, f"cw@c={c:g}"))
            continue
        if protocol == "guard":
            radii = [config.get("guard_eps", 1)]
        elif name == "autoattack":
            radii = config.get("aa_radii", [1, 2, 3, 4])
        elif name in ("pgd100x5", "square"):
            radii = config.get("radii", [2])
        else:
            radii = config.get("radii", [2, 4, 8])
        if any(int(r) != r or not 0 < r <= 255 for r in radii):
            raise ValueError("attack radii must be integers in [1, 255]")
        if name == "autoattack":
            name = "a3" if protocol == "convnet" else "guard-autoattack"
        cases.extend(AttackCase(name, int(r), f"{name}@{int(r)}/255") for r in radii)
    if len({case.key for case in cases}) != len(cases):
        raise ValueError("duplicate attack/radius in configuration")
    return cases


def linf_attack(model, images, labels, *, eps, alpha, steps, random_start=True,
                loss="ce", confidence=50.0):
    """Return a projected perturbation of each image for the designated loss."""
    if steps <= 0 or alpha <= 0 or eps <= 0:
        raise ValueError("steps, step size and epsilon must be positive")
    lower = (images - eps).clamp_min(0)
    upper = (images + eps).clamp_max(1)
    adv = images.detach()
    if random_start:
        adv = (adv + torch.empty_like(adv).uniform_(-eps, eps)).clamp(0, 1)
    with torch.enable_grad():
        for _ in range(steps):
            adv = adv.detach().requires_grad_(True)
            logits = model(adv)
            if loss == "ce":
                objective = F.cross_entropy(logits, labels)
            elif loss == "cw":
                true_logit = logits.gather(1, labels[:, None]).squeeze(1)
                rivals = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf)
                objective = (rivals.amax(dim=1) - true_logit).clamp_max(confidence).mean()
            else:
                raise ValueError(f"unsupported attack loss: {loss}")
            gradient, = torch.autograd.grad(objective, adv)
            adv = (adv.detach() + alpha * gradient.sign()).clamp(lower, upper)
    return adv.detach()


def build_attack(case, model, config, device):
    """Build a callable (images, labels, seed) -> images for one case."""
    name = case.name
    eps = case.radius / 255 if case.radius is not None else None
    guard = config.get("protocol", "convnet") == "guard"
    steps = int(config.get("eval_steps", 10))
    alpha = float(config.get("eval_alpha", 2)) / 255
    if guard:
        # GUARD specifies 100 PGD steps. Its step size is a release setting.
        alpha = float(config.get("guard_alpha", 0.25)) / 255
    if name == "fgsm":
        function = partial(linf_attack, model, eps=eps, alpha=eps, steps=1,
                           random_start=False)
    elif name == "pgd" or (name == "cw" and not guard):
        attack_steps = int(config.get("guard_pgd_steps", 100)) if guard else steps
        function = partial(linf_attack, model, eps=eps, alpha=alpha, steps=attack_steps,
                           loss="cw" if name == "cw" else "ce",
                           confidence=float(config.get("cw_confidence", 50)))
    elif name == "pgd100x5":
        def pgd_restarts(images, labels, seed):
            # One successful restart on an image suffices to count it as a failure.
            # Include clean failures in the union and preserve each success.
            result = images.detach().clone()
            with torch.no_grad():
                survivors = model(images).argmax(1).eq(labels)
            for _ in range(5):
                indices = survivors.nonzero(as_tuple=True)[0]
                if indices.numel() == 0:
                    break
                trial = linf_attack(model, images[indices], labels[indices],
                                    eps=eps, alpha=alpha, steps=100)
                with torch.no_grad():
                    failed = model(trial).argmax(1).ne(labels[indices])
                result[indices] = trial
                survivors[indices[failed]] = False
            return result

        return pgd_restarts
    elif name == "a3":
        raise ValueError("A³ uses the full evaluation split. Run it through evaluate().")
    else:
        try:
            import torchattacks
        except ImportError as exc:
            raise ImportError(f"Install torchattacks==3.5.1 to run {name}.") from exc
        if name == "guard-autoattack":
            def guard_autoattack(images, labels, seed):
                # The GUARD evaluator uses torchattacks' standard ensemble
                # with its default nine targets on both datasets.
                ensemble = torchattacks.AutoAttack(model, norm="Linf", eps=eps, version="standard", seed=seed)
                return ensemble(images, labels)

            return guard_autoattack
        elif name == "cw":
            function = torchattacks.CW(
                model, c=float(config.get("guard_cw_c", 1e-5)),
                steps=int(config.get("guard_cw_steps", 50)), lr=float(config.get("guard_cw_lr", .01)),
            )
        elif name == "vmi":
            function = torchattacks.VMIFGSM(model, eps=eps, alpha=alpha, steps=steps)
        elif name == "jitter":
            function = torchattacks.Jitter(model, eps=eps, alpha=alpha, steps=steps)
        elif name == "mim":
            function = torchattacks.MIFGSM(model, eps=eps, alpha=alpha,
                                           steps=int(config.get("guard_mim_steps", 10)))
        elif name == "square":
            square = torchattacks.Square(model, norm="Linf", eps=eps,
                                         n_queries=int(config.get("square_queries", 5000)), verbose=False)

            def square_attack(images, labels, seed):
                square.seed = seed
                return square(images, labels)

            return square_attack
        else:
            raise ValueError(f"unsupported attack: {name}")
    return lambda images, labels, seed: function(images, labels)
