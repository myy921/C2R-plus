"""Dataset splits for C²R++. Image values stay in [0,1] until model input."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, CIFAR100
from torchvision.datasets.utils import check_integrity


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    image_size: int
    num_classes: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


# MTT's ImageNet-1K class lists, in its published index order, mapped to WNIDs:
# https://github.com/GeorgeCazenavette/mtt-distillation/blob/main/utils.py
# ImageNette and ImageWoof class selections originate at https://github.com/fastai/imagenette.
SUBSETS = {
    "imagenette": (
        "n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
        "n03394916", "n03417042", "n03425413", "n03445777", "n03888257",
    ),
    "imagewoof": (
        "n02096294", "n02093754", "n02111889", "n02088364", "n02086240",
        "n02089973", "n02087394", "n02115641", "n02099601", "n02105641",
    ),
    "imagefruit": (
        "n07753275", "n07753592", "n07745940", "n07747607", "n07749582",
        "n07768694", "n07753113", "n07720875", "n07718472", "n07742313",
    ),
    "imagemeow": (
        "n02123045", "n02123159", "n02123394", "n02123597", "n02124075",
        "n02129165", "n02129604", "n02128925", "n02128757", "n02127052",
    ),
    "imagesquawk": (
        "n01806143", "n02007558", "n01818515", "n02051845", "n02056570",
        "n01614925", "n01843383", "n01518878", "n01860187", "n01819313",
    ),
    "imageyellow": (
        "n02206856", "n12057211", "n07753592", "n07749582", "n12144580",
        "n04146614", "n03530642", "n02129165", "n01773157", "n01531178",
    ),
}

DATASETS = {
    "cifar10": DatasetSpec("cifar10", 32, 10, (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": DatasetSpec("cifar100", 32, 100, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "tinyimagenet": DatasetSpec("tinyimagenet", 64, 200, (0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)),
    "smoke": DatasetSpec("smoke", 32, 2, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
}
for _name in SUBSETS:
    DATASETS[_name] = DatasetSpec(_name, 128, 10, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

_IMAGENETTE_V2_DIRS = ("imagenette2", "imagenette2-160", "imagenette2-320")
IMAGENETTE_V2_SIZES = {"train": 9469, "test": 3925}
IMAGENETTE_V2_SOURCE = "imagenette-v2"


def dataset_spec(name: str) -> DatasetSpec:
    key = name.lower().replace("-", "").replace("_", "")
    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(DATASETS)}.")
    return DATASETS[key]


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.array(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(array).permute(2, 0, 1).to(torch.float32).div_(255)


class _Files(Dataset):
    """Index paths and labels once; decode only images requested by the sampler."""

    def __init__(self, samples: list, classes: tuple, image_size: int, split_root: Path, source=None):
        self.samples = samples
        self.classes = classes
        self.targets = [target for _, target in samples]
        self.image_size = image_size
        self.split_root = split_root
        self.source = source

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            size = (self.image_size, self.image_size)
            if image.size != size:
                image = image.resize(size, Image.Resampling.BILINEAR)
            return _to_tensor(image), target


_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".pgm", ".tiff", ".tif"}


def _scan_classes(split: Path, classes: tuple) -> list:
    samples = []
    for label, wnid in enumerate(classes):
        folder = split / wnid
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing class folder {folder}. Organize this split as <split>/<WNID>/...")
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in _EXTENSIONS)
        if not paths:
            raise ValueError(f"Empty image class {folder}")
        samples.extend((path, label) for path in paths)
    return samples


def _tiny_validation(val: Path, classes: tuple) -> list:
    annotations = val / "val_annotations.txt"
    if not annotations.is_file():
        return _scan_classes(val, classes)
    ids = {wnid: i for i, wnid in enumerate(classes)}
    samples = []
    seen = set()
    for line in annotations.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        filename, wnid, *_ = line.split()
        if wnid not in ids or filename in seen or Path(filename).name != filename:
            raise ValueError(f"Invalid validation annotation in {annotations}: {line!r}")
        path = val / "images" / filename
        if not path.is_file():
            # Some prepared trees move the image but retain the original annotations.
            path = val / wnid / "images" / filename
        if not path.is_file():
            path = val / wnid / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing validation image {filename!r} for class {wnid} under {val}")
        seen.add(filename)
        samples.append((path, ids[wnid]))
    if len({label for _, label in samples}) != len(classes):
        raise ValueError(f"Validation annotations in {annotations} omit one or more training classes")
    return samples


def _split_root(root: Path, name: str, split: str, *, imagenette_v2: bool) -> Path:
    # Pick a dataset tree first so train and val cannot come from different layouts.
    if name == "tinyimagenet":
        candidates = (root, root / "tiny-imagenet-200", root / "tinyimagenet")
    elif name == "imagenette":
        direct_v2 = (root.absolute().name.lower() in _IMAGENETTE_V2_DIRS
                     or root.resolve().name.lower() in _IMAGENETTE_V2_DIRS
                     or (root / "noisy_imagenette.csv").is_file())
        if imagenette_v2:
            candidates = (root,) if direct_v2 else tuple(root / folder for folder in _IMAGENETTE_V2_DIRS)
            if not direct_v2 and (root / name / "noisy_imagenette.csv").is_file():
                candidates += (root / name,)
        else:
            if direct_v2:
                raise ValueError("ConvNet ImageNette uses the ImageNet-1K subset. Supply its data root.")
            candidates = (root, root / "imagenet", root / name)
    else:
        # The six ConvNet benchmarks use ImageNet-1K class subsets. Fastai
        # ImageWoof v2 has the same WNIDs but a different validation split.
        if name == "imagewoof" and (root.resolve().name.lower() in
                                    ("imagewoof2", "imagewoof2-160", "imagewoof2-320")
                                    or (root / "noisy_imagewoof.csv").is_file()):
            raise ValueError("ConvNet ImageWoof uses the ImageNet-1K subset. Supply its data root.")
        candidates = (root, root / "imagenet", root / name)
    for path in candidates:
        if (path / "train").is_dir() or (path / "val").is_dir():
            selected = path / split
            if not selected.is_dir():
                raise FileNotFoundError(f"Missing {split}/ for {name} under {path}")
            return selected
    if imagenette_v2:
        raise FileNotFoundError(f"Cannot locate ImageNette v2 {split}/ under {root}. "
                                "Pass the extracted imagenette2 directory or its parent.")
    raise FileNotFoundError(f"Cannot locate {split}/ for {name} under {root}. Pass the extracted dataset root.")


class _CIFARIntegrity:
    # Torchvision ordinarily verifies train AND test, even when only one is requested.
    def _check_integrity(self):
        folder = Path(self.root) / self.base_folder
        files = self.train_list if self.train else self.test_list
        return (check_integrity(folder / self.meta["filename"], self.meta["md5"])
                and all(check_integrity(folder / name, md5) for name, md5 in files))


class _CIFAR10Split(_CIFARIntegrity, CIFAR10):
    pass


class _CIFAR100Split(_CIFARIntegrity, CIFAR100):
    pass


class _SmokeData(Dataset):
    """Deterministic, disjoint offline splits for checking the training pipeline."""

    def __init__(self, count_per_class: int, seed: int):
        generator = torch.Generator().manual_seed(seed)
        self.classes = ("class-0", "class-1")
        self.targets = [i % 2 for i in range(2 * count_per_class)]
        self.images = torch.rand(len(self.targets), 3, 32, 32, generator=generator) * 0.35
        for i, target in enumerate(self.targets):
            self.images[i, target, 8:24, 8:24] += 0.55

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


def build_split(name: str, root: str | Path, split: str, download: bool = False, *, protocol="convnet"):
    """Load only the requested training or held-out test/validation split."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    if protocol not in ("convnet", "guard"):
        raise ValueError("protocol must be 'convnet' or 'guard'")
    spec = dataset_spec(name)
    root = Path(root).expanduser()
    train = split == "train"
    if spec.name == "smoke":
        return _SmokeData(32, 1701) if train else _SmokeData(8, 1702)
    if spec.name in ("cifar10", "cifar100"):
        cls = _CIFAR10Split if spec.name == "cifar10" else _CIFAR100Split
        return cls(root, train=train, download=download, transform=_to_tensor)
    imagenette_v2 = spec.name == "imagenette" and protocol == "guard"
    folder = _split_root(root, spec.name, "train" if train else "val", imagenette_v2=imagenette_v2)
    if spec.name == "tinyimagenet":
        annotations = folder / "val_annotations.txt"
        wnids = folder.parent / "wnids.txt"
        if wnids.is_file():
            classes = tuple(sorted(line.strip() for line in wnids.read_text(encoding="utf-8").splitlines()
                                   if line.strip()))
        elif not train and annotations.is_file():
            classes = tuple(sorted({line.split()[1] for line in annotations.read_text(encoding="utf-8").splitlines()
                                    if line.strip()}))
        else:
            classes = tuple(sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("n")))
        if (len(set(classes)) != spec.num_classes or len(classes) != spec.num_classes
                or any(len(c) != 9 or not (c.startswith("n") and c[1:].isascii() and c[1:].isdigit())
                       for c in classes)):
            raise ValueError(f"Tiny ImageNet requires {spec.num_classes} classes in {folder}; found {len(classes)}")
        samples = _scan_classes(folder, classes) if train else _tiny_validation(folder, classes)
    else:
        classes = SUBSETS[spec.name]
        samples = _scan_classes(folder, classes)
    if spec.name == "imagenette":
        expected = IMAGENETTE_V2_SIZES[split]
        if imagenette_v2 and len(samples) != expected:
            raise ValueError(f"ImageNette v2 {folder.name} requires {expected:,} images; "
                             f"found {len(samples):,} in {folder}")
        if not imagenette_v2 and len(samples) == expected:
            raise ValueError(f"{folder} has the ImageNette v2 {folder.name} size ({expected:,}). "
                             "ConvNet ImageNette uses the ImageNet-1K subset.")
    return _Files(samples, classes, spec.image_size, folder, source=IMAGENETTE_V2_SOURCE if imagenette_v2 else None)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(name, split, dataset):
    """Identify the ordered class mapping, labels, sample identities and image contents."""
    head = [name, split, list(dataset.classes), len(dataset)]
    digest = hashlib.sha256(json.dumps(head, ensure_ascii=False).encode("utf-8"))
    digest.update(np.asarray(dataset.targets, dtype="<i8").tobytes())
    if isinstance(dataset, _Files):
        for path, _ in dataset.samples:
            relative = path.relative_to(dataset.split_root).as_posix().encode("utf-8")
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(bytes.fromhex(file_digest(path)))
    else:
        # CIFAR pixels are a transposed NumPy view. Hash in logical image order.
        pixels = dataset.images.numpy() if isinstance(dataset, _SmokeData) else dataset.data
        digest.update(json.dumps([pixels.shape, pixels.dtype.str]).encode())
        for offset in range(0, len(pixels), 256):
            digest.update(np.ascontiguousarray(pixels[offset:offset + 256]))
    identity = {"sha256": digest.hexdigest(), "samples": len(dataset)}
    if isinstance(dataset, _Files) and dataset.source:
        identity["source"] = dataset.source
    return identity


class DataSplits:
    """One study invocation lazily opens and fingerprints each required split once."""

    def __init__(self, name, root, download=False, *, protocol="convnet"):
        self.name, self.root, self.download = name, root, download
        self.protocol = protocol
        self._datasets = {}
        self._fingerprints = {}

    def get(self, split):
        if split not in self._datasets:
            dataset = build_split(self.name, self.root, split, self.download, protocol=self.protocol)
            for previous in self._datasets.values():
                if tuple(previous.classes) != tuple(dataset.classes):
                    raise ValueError("Train and evaluation class mappings do not match")
            self._datasets[split] = dataset
        return self._datasets[split]

    def fingerprints(self, splits):
        for split in splits:
            if split not in self._fingerprints:
                self._fingerprints[split] = split_fingerprint(self.name, split, self.get(split))
        return {split: self._fingerprints[split] for split in splits}


def build_data(name: str, root: str | Path, download: bool = False, *, protocol="convnet"):
    """Return both splits, each serving (raw float32 RGB tensor, int class)."""
    data = DataSplits(name, root, download, protocol=protocol)
    return data.get("train"), data.get("test")
