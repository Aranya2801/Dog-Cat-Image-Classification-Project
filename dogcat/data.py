"""Data loading for the cats-vs-dogs experiments.

Expected layout (this is what cats_and_dogs_filtered.zip unpacks to):

    data/cats_and_dogs_filtered/
        train/{cats,dogs}/*.jpg       -> split into train / val (see make_splits)
        validation/{cats,dogs}/*.jpg  -> used ONLY as the held-out test set

In the old Keras notebook I used the validation folder both for picking the
epoch and for reporting accuracy, which leaks. Here model selection happens on
a val split carved out of train/, and validation/ is touched once at the end.
"""

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["cat", "dog"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EXTS = {".jpg", ".jpeg", ".png"}


def list_images(folder):
    folder = Path(folder)
    items = []
    for label, sub in enumerate(["cats", "dogs"]):
        for p in sorted((folder / sub).iterdir()):
            if p.suffix.lower() in EXTS:
                items.append((str(p), label))
    return items


def make_splits(root, out_file, val_size=300, seed=0):
    """Stratified train/val split of train/, test = validation/. Written to json
    so every run (and every seed) sees exactly the same images."""
    root = Path(root)
    train_items = list_images(root / "train")
    rng = random.Random(seed)
    by_class = {0: [], 1: []}
    for it in train_items:
        by_class[it[1]].append(it)
    train, val = [], []
    for items in by_class.values():
        rng.shuffle(items)
        n_val = val_size // 2
        val += items[:n_val]
        train += items[n_val:]
    splits = {
        "train": sorted(train),
        "val": sorted(val),
        "test": list_images(root / "validation"),
    }
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(splits, f)
    return splits


def load_splits(root, split_file):
    if not Path(split_file).exists():
        return make_splits(root, split_file)
    with open(split_file) as f:
        return json.load(f)


def subsample(items, fraction, seed):
    """Class-balanced subset, used for the data-efficiency experiment."""
    if fraction >= 1.0:
        return items
    rng = random.Random(seed)
    out = []
    for label in (0, 1):
        cls = [it for it in items if it[1] == label]
        rng.shuffle(cls)
        out += cls[: max(1, int(round(len(cls) * fraction)))]
    return sorted(out)


def _resize_short(img, size):
    w, h = img.size
    s = size / min(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)


class ImageList(Dataset):
    """List of (path, label). With cache_size set, every image is decoded and
    resized once up front - on 2 CPU cores JPEG decoding was the bottleneck,
    not the model."""

    def __init__(self, items, transform=None, cache_size=None, corruption=None):
        self.items = items
        self.transform = transform
        self.corruption = corruption  # callable(PIL) -> PIL, applied before transform
        self.cache = None
        if cache_size:
            self.cache = [_resize_short(Image.open(p).convert("RGB"), cache_size) for p, _ in items]

    def __len__(self):
        return len(self.items)

    def get_image(self, i):
        if self.cache is not None:
            return self.cache[i]
        return Image.open(self.items[i][0]).convert("RGB")

    def __getitem__(self, i):
        img = self.get_image(i)
        if self.corruption is not None:
            img = self.corruption(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.items[i][1]


def build_transforms(cfg, train):
    size = cfg["img_size"]
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if cfg.get("aug", "standard") == "keras":
        # roughly what ImageDataGenerator(shear=0.2, zoom=0.2, flip) did in v1,
        # and the image gets squashed to a square like flow_from_directory does
        if train:
            return T.Compose([
                T.Resize((size, size)),
                T.RandomAffine(degrees=0, shear=11, scale=(0.8, 1.2)),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                norm,
            ])
        return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])

    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            norm,
        ])
    return T.Compose([
        T.Resize(int(size * 1.1)),
        T.CenterCrop(size),
        T.ToTensor(),
        norm,
    ])


def build_loaders(cfg, seed=0, fraction=1.0):
    splits = load_splits(cfg["data_root"], cfg["split_file"])
    cache = int(cfg["img_size"] * 1.15) if cfg.get("cache", True) else None
    train_items = subsample(splits["train"], fraction, seed)

    train_ds = ImageList(train_items, build_transforms(cfg, True), cache)
    val_ds = ImageList(splits["val"], build_transforms(cfg, False), cache)
    test_ds = ImageList(splits["test"], build_transforms(cfg, False), cache)

    g = torch.Generator().manual_seed(seed)
    nw = cfg.get("num_workers", 0)
    bs = cfg["batch_size"]
    train_dl = DataLoader(train_ds, bs, shuffle=True, num_workers=nw, generator=g, drop_last=len(train_ds) > bs)
    val_dl = DataLoader(val_ds, bs * 2, shuffle=False, num_workers=nw)
    test_dl = DataLoader(test_ds, bs * 2, shuffle=False, num_workers=nw)
    return train_dl, val_dl, test_dl
