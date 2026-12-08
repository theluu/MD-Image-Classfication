"""Datasets, transforms and DataLoaders for ImageFolder-style datasets.

Expected layout (Roboflow "folder" export is supported as-is, `valid/` == `val/`)::

    data/
      train/<class_name>/*.jpg
      val/<class_name>/*.jpg      (or valid/)
      test/<class_name>/*.jpg     (optional)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SPLIT_ALIASES = {
    "train": ("train",),
    "val": ("val", "valid", "validation"),
    "test": ("test",),
}


def resolve_split_dir(data_dir: str | Path, split: str) -> Path | None:
    """Return the directory of a split (accepting aliases such as `valid`), or None."""
    root = Path(data_dir)
    for name in SPLIT_ALIASES[split]:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    return None


def build_transforms(image_size: int, train: bool, hflip: bool = False) -> transforms.Compose:
    """Augmentation for training, deterministic resize + normalise for evaluation."""
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ])
    augment = [
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
    ]
    if hflip:
        augment.append(transforms.RandomHorizontalFlip(p=0.5))
    return transforms.Compose([*augment, transforms.ToTensor(), normalize])


def class_counts(dataset: datasets.ImageFolder) -> list[int]:
    counts = Counter(dataset.targets)
    return [counts.get(i, 0) for i in range(len(dataset.classes))]


def inverse_frequency_weights(counts: list[int]) -> torch.Tensor:
    """Class weights w_c = N / (C * n_c); balanced classes give all-ones."""
    counts_t = torch.tensor(counts, dtype=torch.float)
    if (counts_t == 0).any():
        raise ValueError(f"Every class needs at least one training image, got counts={counts}")
    return counts_t.sum() / (len(counts) * counts_t)


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader | None
    class_names: list[str]
    train_counts: list[int]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device,
                sampler=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def load_split(data_dir: str | Path, split: str, image_size: int, train: bool = False,
               hflip: bool = False) -> datasets.ImageFolder:
    split_dir = resolve_split_dir(data_dir, split)
    if split_dir is None:
        raise FileNotFoundError(
            f"Split '{split}' not found in '{data_dir}' (looked for {SPLIT_ALIASES[split]}). "
            "Run: python scripts/download_data.py"
        )
    return datasets.ImageFolder(split_dir, transform=build_transforms(image_size, train, hflip))


def create_dataloaders(
    data_dir: str | Path = "data",
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    device: torch.device | None = None,
    balanced_sampler: bool = False,
    hflip: bool = False,
) -> DataBundle:
    """Build train / val (/ test) loaders and validate that the class lists agree."""
    device = device or torch.device("cpu")
    train_ds = load_split(data_dir, "train", image_size, train=True, hflip=hflip)
    val_ds = load_split(data_dir, "val", image_size)
    test_dir = resolve_split_dir(data_dir, "test")
    test_ds = load_split(data_dir, "test", image_size) if test_dir else None

    if len(train_ds.classes) < 2:
        raise ValueError(f"Need at least 2 classes, found {train_ds.classes}")
    for name, ds in (("val", val_ds), ("test", test_ds)):
        if ds is not None and ds.classes != train_ds.classes:
            raise ValueError(
                f"Class folders differ between train and {name}: "
                f"train={train_ds.classes}, {name}={ds.classes}"
            )

    counts = class_counts(train_ds)
    sampler = None
    if balanced_sampler:
        per_class = inverse_frequency_weights(counts)
        sample_weights = per_class[torch.tensor(train_ds.targets)]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    return DataBundle(
        train_loader=make_loader(train_ds, batch_size, True, num_workers, device, sampler),
        val_loader=make_loader(val_ds, batch_size, False, num_workers, device),
        test_loader=make_loader(test_ds, batch_size, False, num_workers, device) if test_ds else None,
        class_names=train_ds.classes,
        train_counts=counts,
    )
