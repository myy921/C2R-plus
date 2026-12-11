"""Clean student training, robust-reference preparation and paper metrics.

Loaders supply image tensors in [0, 1] and integer class labels. Models take
channel-normalized inputs and return logits. The returned student/reference
keeps this convention, including when saved and restored independently.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .attacks import attack_cases, build_attack, linf_attack
from .adaptive_evaluation import adaptive_accuracy
from .seeds import derive_seed


class _PixelModel(nn.Module):
    """Allow pixel-space training and evaluation of a normalized-input model."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, -1, 1, 1))
        if self.mean.shape != self.std.shape or not (self.std > 0).all():
            raise ValueError("supply a mean and a positive standard deviation for each channel")

    def forward(self, pixels):
        return self.model((pixels - self.mean) / self.std)


def _fit(model, loader, config, device, *, reference):
    wrapper = _PixelModel(model, config["mean"], config["std"]).to(device)
    if reference:
        epochs = int(config.get("reference_epochs", 20))
        milestones = config.get("reference_milestones", [])
        lr = float(config.get("reference_lr", .01))
    else:
        epochs = int(config.get("eval_epochs", 1001))
        milestones = config.get("eval_milestones", [500, 1000])
        lr = float(config.get("student_lr", .01))
    if epochs < 1:
        raise ValueError("training requires at least one epoch")
    reference_eps = float(config.get("reference_eps", 8)) if reference else 0
    if not 0 <= reference_eps <= 255:
        raise ValueError("reference_eps must be in [0, 255] in units of 1/255")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr,
        momentum=float(config.get("student_momentum", .9)),
        weight_decay=float(config.get("student_weight_decay", 5e-4)),
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=.1)
    for _ in range(epochs):
        wrapper.train()
        seen = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device, dtype=torch.long)
            if reference_eps > 0:
                # Freeze running statistics during inner maximization, update
                # them on the adversarial batch in the outer optimizer step.
                wrapper.eval()
                images = linf_attack(
                    wrapper, images, labels, eps=reference_eps / 255,
                    alpha=float(config.get("reference_alpha", 2)) / 255,
                    steps=int(config.get("reference_steps", 10)),
                )
                wrapper.train()
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(wrapper(images), labels).backward()
            optimizer.step()
            seen += labels.numel()
        if not seen:
            raise ValueError("empty training loader")
        scheduler.step()
    return model.eval()


def fit_student(model, train_data_loader, config, device):
    """Train an independently initialized evaluation student with clean SGD."""
    return _fit(model, train_data_loader, config, device, reference=False)


def train_reference(model, train_loader, config, device):
    """Fit the reference on real data; zero reference radius trains the clean control."""
    return _fit(model, train_loader, config, device, reference=True)


def _benchmark(model, loader, config, device):
    wrapper = _PixelModel(model, config["mean"], config["std"]).to(device).eval()
    cases = attack_cases(config)
    adaptive_cases = [case for case in cases if case.name == "a3"]
    dataset = config.get("dataset")
    functions = {case.key: build_attack(case, wrapper, config, device) for case in cases if case.name != "a3"}
    pixel_batches, label_batches = [], []
    correct = dict.fromkeys(functions, 0)
    clean_correct = 0
    total = 0
    run_seed = int(config.get("seed", 0))
    for batch, (images, labels) in enumerate(loader):
        if adaptive_cases:
            pixel_batches.append(images.detach().cpu())
            label_batches.append(labels.detach().to(device="cpu", dtype=torch.long))
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        with torch.no_grad():
            logits = wrapper(images)
            clean_correct += logits.argmax(dim=1).eq(labels).sum().item()
            if adaptive_cases and dataset is None:
                # Standalone evaluate() callers need not duplicate dataset metadata for paper shapes.
                paper_shapes = {(10, 32, 32): "cifar10", (100, 32, 32): "cifar100",
                                (200, 64, 64): "tinyimagenet"}
                dataset = paper_shapes.get((logits.shape[1], *images.shape[-2:]))
                if dataset is None:
                    raise ValueError("Specify the CIFAR-10, CIFAR-100 or TinyImageNet dataset for Table II A³")
        total += len(labels)
        for key, benchmark in functions.items():
            # Keep each attack's random start stable across paired methods and
            # across invocations that evaluate different subsets of attacks.
            seed = derive_seed(run_seed, f"attack:{key}", batch)
            torch.manual_seed(seed)
            with torch.enable_grad():
                perturbed = benchmark(images, labels, seed)
            with torch.no_grad():
                correct[key] += wrapper(perturbed).argmax(dim=1).eq(labels).sum().item()
    if not total:
        raise ValueError("empty evaluation loader")
    if adaptive_cases:
        # The A³ scheduler ranks surviving examples across the entire held-out split.
        batch_size = getattr(loader, "batch_size", None) or len(pixel_batches[0])
        pixels = torch.cat(pixel_batches)
        targets = torch.cat(label_batches)
        pixel_batches.clear()
        label_batches.clear()
        for case in adaptive_cases:
            correct[case.key] = adaptive_accuracy(
                wrapper, pixels, targets, dataset=dataset, eps=case.radius / 255,
                batch_size=batch_size, device=device, seed=derive_seed(run_seed, f"attack:{case.key}"),
                budget=config.get("a3_budget", 100),
            )
    clean = 100 * clean_correct / total
    accuracies = {name: 100 * value / total for name, value in correct.items()}
    # Additional summaries can report degradation alongside clean and PGD accuracy.
    pgd = accuracies.get("pgd@2/255")
    drop_rate = 100 * (1 - pgd / clean) if clean and pgd is not None else None
    return {"samples": total, "clean": clean, "attacks": accuracies, "pgd_drop_rate": drop_rate}


def evaluate(model, test_loader, config, device):
    """Return clean and per-attack top-1 accuracies (percent of all test data).

    Each attack starts from the original images. Tables II and IV(a) share the
    full-split ConvNet AutoAttack evaluator. The ResNet-18 GUARD comparison
    uses its separate standard ensemble. DR is returned for PGD at 2/255.
    """
    modes = [(module, module.training) for module in model.modules()]
    trainable = [p for p in model.parameters() if p.requires_grad]
    device = torch.device(device)
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        # Optimization-based CW backpropagates through the classifier to
        # its image variable. Evaluation must not accumulate weight gradients.
        for parameter in trainable:
            parameter.requires_grad_(False)
        with torch.random.fork_rng(devices=devices):
            return _benchmark(model, test_loader, config, device)
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)
        for module, was_training in modes:
            module.training = was_training
