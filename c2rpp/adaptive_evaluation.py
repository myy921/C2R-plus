"""Dataset-level Linf robust accuracy for Table II's local classification students.

Adapted from Adaptive_Auto_Attack_main.py, Liu et al., CVPR 2022, revision
c3650cdbc85ff90833bbadef26e52548096841b0 of liuye6666/adaptive_auto_attack.
The published driver ranks examples and shares initialization statistics across
the entire test set. Mini-batches here only limit device memory. TinyImageNet
uses the CIFAR-100 schedule with its own 200 output classes.

MIT License

Copyright (c) 2022 ly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
import random

import numpy as np
import torch


_CLASSES = {"cifar10": 10, "cifar100": 100, "tinyimagenet": 200}
# For each later round: retained fraction, max margin steps, ADI steps, passes.
_LOW_ADI = (
    (.7, 25, 7, 1), (.6, 30, 7, 1), (.5, 30, 7, 1), (.4, 35, 7, 1),
    (.3, 40, 7, 1), (.2, 45, 7, 1), (.1, 50, 7, 1), (.1, 50, 7, 4),
    (.065, 55, 7, 4), (.03, 60, 7, 50),
)
_HIGH_ADI = (
    (1., 5, 10, 10), (1., 5, 15, 1), (1., 10, 15, 1), (1., 10, 10, 1),
    (1., 15, 10, 1), (1., 18, 10, 1), (1., 20, 10, 1), (.8, 25, 10, 5),
    (.5, 35, 10, 5), (.5, 45, 10, 20),
)


def _uniform(shape, low, high, generator, device):
    return torch.empty(shape, device="cpu").uniform_(low, high, generator=generator).to(device)


def _margin(logits, labels):
    own = logits.gather(1, labels[:, None])
    return logits.scatter(1, labels[:, None], -torch.inf).amax(dim=1) - own.squeeze(1)


def _initial_directions(order, labels, epoch, stage, bias, signs, generator, rng):
    size, classes = order.shape
    device = labels.device
    directions = _uniform((size, classes), -1., 1., generator, device)
    if stage < 2:
        return directions
    threshold = 9 if classes == 10 else 14
    target = order[:, -2 - epoch % threshold]
    rows = torch.arange(size, device=device)
    scale = classes / 10
    wrong, correct = signs
    if bias or (wrong > 0 and correct > 0):
        directions[rows, labels] = scale * rng.uniform(-.1, .5)
        directions[rows, target] = scale * .8
    elif wrong < 0 and correct > 0:
        directions[rows, labels] = scale * rng.uniform(-.1, .5)
        directions[rows, target] = -scale * .8
    elif wrong < 0 and correct < 0:
        directions[rows, labels] = scale * rng.uniform(-.5, .1)
        directions[rows, target] = -scale * .8
    elif wrong >= 0 and correct <= 0:
        directions[rows, labels] = scale * rng.uniform(-.5, .1)
        directions[rows, target] = scale * .8
    if not bias and classes > 10:
        directions[rows, labels] = scale * rng.uniform(-.5, .1)
        directions[rows, target] = scale * .8
    if stage >= (11 if bias else 10):
        if bias:
            directions[rows, labels] = 0.
        else:
            target = order[:, -2 - epoch % (4 if classes == 10 else threshold)]
            directions[rows, labels] = scale * rng.uniform(-.8, .1)
        directions[rows, target] = scale * .8
    return directions


def _batch_pass(model, images, labels, ranking, eps, steps, adi, epoch, stage, bias,
                signs, generator, rng, distribution):
    """Evaluate one batch of a restart and contribute successful directions."""
    x = (images + _uniform(images.shape, -eps, eps, generator, images.device)).clamp(0, 1)
    weights = _initial_directions(ranking, labels, epoch, stage, bias, signs, generator, rng)
    survivors = torch.ones(len(images), dtype=torch.bool, device=images.device)
    maximum = torch.full((len(images),), -100000., device=images.device)
    backward_count = adi_successes = 0
    classes = ranking.shape[1]
    for iteration in range(adi + steps):
        ids = torch.where(survivors)[0]
        if ids.numel() == 0:
            if iteration < adi:
                adi_successes = len(images)
            break
        active_labels = labels[ids]
        active_inputs = x[ids].detach().requires_grad_(True)
        with torch.enable_grad():
            logits = model(active_inputs)
            loss = ((logits * weights[ids]).sum() if iteration < adi
                    else _margin(logits, active_labels).sum())
            gradient, = torch.autograd.grad(loss, active_inputs)
        backward_count += ids.numel()
        step = eps
        if iteration >= adi:
            minimum = eps * (.1 if steps <= 10 else .001)
            phase = math.pi * (iteration - adi) / (steps + 1)
            step = minimum + (eps - minimum) * (1 + math.cos(phase)) / 2
        with torch.no_grad():
            center = images[ids]
            offset = (active_inputs + step * gradient.sign() - center).clamp(-eps, eps)
            x[ids] = (center + offset).clamp(0, 1)
            logits = model(x[ids])
            predictions = logits.argmax(1)
            maximum[ids] = torch.maximum(maximum[ids], _margin(logits, active_labels))
            escaped = predictions != active_labels
            survivors[ids] = ~escaped
            success_stat_index = iteration
            if adi and escaped.any():
                hits = ids[escaped]
                ordered = ranking[hits]
                vectors = weights[hits].gather(1, ordered).cpu().numpy()
                ranks = (ordered == predictions[escaped, None]).to(torch.int64).argmax(1).cpu().numpy()
                distribution[0, :classes] += vectors.sum(axis=0, dtype=np.float64)
                distribution[0, classes] += len(hits)
                # Keep the rank-bin convention of the authors' multiclass driver.
                np.add.at(distribution[:, :classes], 9 - ranks, vectors)
                np.add.at(distribution[:, classes], 9 - ranks, 1.)
                # In the released driver, the direction-aggregation loop index
                # supplies the subsequent success-statistic check on these steps.
                success_stat_index = len(hits) - 1
            if adi and success_stat_index == adi - 1:
                adi_successes = len(images) - int(survivors.sum())
    return survivors.cpu().numpy(), maximum.cpu().numpy(), backward_count, adi_successes


def adaptive_accuracy(pixel_model, raw_images_cpu, labels_cpu, *, eps, batch_size, seed,
                      device, dataset, budget=100):
    """Return the number of robustly correct examples over a complete validation split.

    pixel_model accepts raw floating-point RGB images and applies the student's
    normalization internally. budget is the upstream average_num scheduling input.
    """
    if dataset not in _CLASSES:
        raise ValueError("Table II A³ supports CIFAR-10, CIFAR-100, and TinyImageNet")
    images, labels = raw_images_cpu, labels_cpu
    if (images.device.type != "cpu" or labels.device.type != "cpu" or labels.dtype != torch.long
            or images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point()
            or labels.shape != (len(images),) or len(images) == 0):
        raise ValueError("A³ requires a nonempty CPU RGB tensor and corresponding integer labels")
    if not (0 < eps <= 1) or batch_size < 1 or not isinstance(budget, int) or budget < 1:
        raise ValueError("Use a positive radius, batch size, and integer A³ budget")
    classes = _CLASSES[dataset]
    if labels.min() < 0 or labels.max() >= classes:
        raise ValueError("Labels do not match the selected dataset")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rng = random.Random(seed)
    total = len(images)
    survivors = np.ones(total, dtype=bool)
    ranking = np.empty((total, classes), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            region = slice(start, min(start + batch_size, total))
            x, y = images[region].to(device), labels[region].to(device)
            if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
                raise ValueError("A³ inputs must be finite RGB pixels in [0, 1]")
            logits = pixel_model(x)
            if logits.shape != (len(x), classes):
                raise ValueError(f"Expected {classes} classifier logits for {dataset}")
            corner = eps * _uniform(x.shape, -eps, eps, generator, device).sign()
            kicked = pixel_model((x + corner).clamp(0, 1))
            survivors[region] = ((logits.argmax(1) == y) & (kicked.argmax(1) == y)).cpu().numpy()
            values = kicked.cpu().numpy()
            ranking[region] = np.argpartition(values, values.argmin(axis=1), axis=1)

    maximum = np.where(survivors, -100000., 1.)
    distribution = np.zeros((classes, classes + 1))
    signs = (0., 0.)
    first_pass_correct = adi_successes = spent = 0
    epoch = -2
    for stage in range(13):
        count = int(survivors.sum())
        if count == 0:
            break
        if stage == 2:
            ranks = np.arange(1, classes)
            signs = (distribution[ranks, classes - ranks - 1].sum(), distribution[ranks, classes - 1].sum())
        bias = stage > 2 and adi_successes >= .05 * first_pass_correct
        if stage < 3:
            fraction, max_steps, adi, passes = 1., 8, (0 if stage == 0 else 7), 1
        else:
            fraction, max_steps, adi, passes = (_HIGH_ADI if bias else _LOW_ADI)[stage - 3]
        if count < .1 * total:
            fraction = 1.
            passes += 10
        for _ in range(passes):
            epoch += 1
            count = int(survivors.sum())
            if count == 0:
                break
            keep = min(max(100, int(count * fraction)), count)
            threshold_index = total - count + keep
            threshold = np.partition(maximum, -threshold_index)[-threshold_index]
            ids = np.flatnonzero(survivors & (maximum >= threshold) & (maximum < 0))
            if not len(ids):
                break
            # Match the released scheduler, including its lower step clamp.
            remaining = total * budget - spent
            estimate = int(remaining / (passes * (13 - stage)) * len(ids))
            steps = min(max(estimate, 15), max_steps + adi)
            for start in range(0, len(ids), batch_size):
                indices = ids[start:start + batch_size]
                order = torch.as_tensor(ranking[indices], device=device)
                kept, margins, cost, successes = _batch_pass(
                    pixel_model, images[indices].to(device), labels[indices].to(device),
                    order, eps, steps, adi, epoch, stage, bias, signs, generator, rng, distribution,
                )
                survivors[indices] = kept
                maximum[indices] = np.maximum(maximum[indices], margins)
                spent += cost
                adi_successes += successes
            if stage == 0:
                first_pass_correct = int(survivors[ids].sum())
    return int(survivors.sum())
