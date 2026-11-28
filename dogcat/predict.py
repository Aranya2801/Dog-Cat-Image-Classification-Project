"""Classify images with a trained run.

    python -m dogcat.predict --run runs/main/resnet18_ft/seed0 path/to/img.jpg [more.jpg ...]
    python -m dogcat.predict --run runs/main/resnet18_ft/seed0 some_folder/ --cam cams/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import CLASSES, EXTS, build_transforms
from .models import build_model


class Predictor:
    def __init__(self, run_dir):
        run_dir = Path(run_dir)
        with open(run_dir / "config.json") as f:
            self.cfg = json.load(f)
        self.cfg["pretrained"] = False
        self.model = build_model(self.cfg)
        self.model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
        self.model.eval()
        self.tf = build_transforms(self.cfg, train=False)
        # use the temperature from evaluate.py if it's there, so confidences mean something
        self.T = 1.0
        if (run_dir / "metrics.json").exists():
            with open(run_dir / "metrics.json") as f:
                self.T = json.load(f)["temperature"]

    @torch.no_grad()
    def __call__(self, img):
        x = self.tf(img.convert("RGB")).unsqueeze(0)
        p = (self.model(x) / self.T).softmax(1)[0].numpy()
        k = int(p.argmax())
        return {"label": CLASSES[k], "confidence": float(p[k]), "p_cat": float(p[0]), "p_dog": float(p[1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cam", help="folder to write Grad-CAM overlays into")
    args = ap.parse_args()

    pred = Predictor(args.run)
    files = []
    for p in map(Path, args.paths):
        files += sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS) if p.is_dir() else [p]

    cam = None
    if args.cam:
        from .gradcam import GradCAM, overlay
        cam = GradCAM(pred.model)
        Path(args.cam).mkdir(parents=True, exist_ok=True)

    for f in files:
        img = Image.open(f)
        r = pred(img)
        print(f"{f}\t{r['label']}\t{r['confidence']:.3f}")
        if cam is not None:
            x = pred.tf(img.convert("RGB")).unsqueeze(0)
            heat, _ = cam(x)
            shown = np.asarray(img.convert("RGB").resize(heat.shape[::-1]))
            Image.fromarray(overlay(shown, heat)).save(Path(args.cam) / f"{f.stem}_cam.png")


if __name__ == "__main__":
    main()
