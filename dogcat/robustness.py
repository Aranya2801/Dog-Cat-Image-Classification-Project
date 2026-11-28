"""Accuracy under simple image corruptions (in the spirit of ImageNet-C,
Hendrycks & Dietterich 2019, but only five types and three severities).

    python -m dogcat.robustness --run runs/main/resnet18_ft/seed0

Corruptions are applied to the image *before* the usual eval resize/crop, and
are seeded per image so every model sees the exact same corrupted test set.
"""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader

from .data import ImageList, build_transforms, load_splits
from .models import build_model

SEVERITIES = [1, 2, 3]


def gaussian_noise(img, s, rng):
    sigma = [0.04, 0.08, 0.16][s - 1]
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = np.clip(a + rng.normal(0, sigma, a.shape), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8))


def blur(img, s, rng):
    return img.filter(ImageFilter.GaussianBlur([1, 2, 3][s - 1]))


def darken(img, s, rng):
    return ImageEnhance.Brightness(img).enhance([0.6, 0.4, 0.25][s - 1])


def jpeg(img, s, rng):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=[30, 15, 7][s - 1])
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def low_res(img, s, rng):
    f = [2, 3, 4][s - 1]
    w, h = img.size
    return img.resize((max(1, w // f), max(1, h // f)), Image.BILINEAR).resize((w, h), Image.BILINEAR)


CORRUPTIONS = {"noise": gaussian_noise, "blur": blur, "dark": darken, "jpeg": jpeg, "low_res": low_res}


class Corrupt:
    def __init__(self, fn, severity, seed=0):
        self.fn, self.s, self.seed, self.i = fn, severity, seed, 0

    def __call__(self, img):
        rng = np.random.default_rng(self.seed + self.i)
        self.i += 1
        return self.fn(img, self.s, rng)


@torch.no_grad()
def accuracy(model, ds, bs=64):
    correct = 0
    for x, y in DataLoader(ds, bs, shuffle=False):
        correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(ds)


def run(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    cfg["pretrained"] = False  # weights come from best.pt
    model = build_model(cfg)
    model.load_state_dict(torch.load(run_dir / "best.pt"))
    model.eval()
    torch.set_num_threads(int(os.environ.get("DOGCAT_THREADS", cfg.get("threads", 2))))

    splits = load_splits(cfg["data_root"], cfg["split_file"])
    tf = build_transforms(cfg, train=False)
    # cache at a fixed size for every model so the corruption strength is comparable
    base = ImageList(splits["test"], tf, cache_size=184)
    results = {"clean": accuracy(model, base)}
    for name, fn in CORRUPTIONS.items():
        for s in SEVERITIES:
            ds = ImageList(splits["test"], tf)
            ds.cache = base.cache
            ds.corruption = Corrupt(fn, s)
            results[f"{name}_{s}"] = accuracy(model, ds)
        print(name, [round(results[f"{name}_{s}"], 3) for s in SEVERITIES])
    corrupted = [v for k, v in results.items() if k != "clean"]
    results["mean_corrupted"] = float(np.mean(corrupted))
    with open(run_dir / "robustness.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"clean {results['clean']:.3f}  mean corrupted {results['mean_corrupted']:.3f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    run(ap.parse_args().run)


if __name__ == "__main__":
    main()
