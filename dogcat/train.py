"""Train one model.

    python -m dogcat.train --config configs/resnet18_ft.yaml --seed 0
    python -m dogcat.train --config configs/small_cnn.yaml --fraction 0.25 --out runs/de/small_cnn_f0.25

Writes to the run dir: config.json, history.json, best.pt and logits.npz
(val + test logits from the best-on-val epoch, so evaluation never needs the GPU/CPU again).
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data import build_loaders
from .models import build_model, count_params, head_parameters, set_frozen_bn_eval


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path, **overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base:
        merged = load_config(Path(path).parent / base)
        merged.update(cfg)
        cfg = merged
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def make_optimizer(model, cfg):
    head = {id(p) for p in head_parameters(model)}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head]
    groups = [{"params": [p for p in model.parameters() if id(p) in head], "lr": cfg["lr_head"]}]
    if body:
        groups.append({"params": body, "lr": cfg.get("lr_backbone", cfg["lr_head"])})
    return torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.05))


def lr_lambda(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * t))
    return f


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    out, ys = [], []
    for x, y in loader:
        out.append(model(x).float())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def train(cfg, seed, fraction, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))

    train_dl, val_dl, test_dl = build_loaders(cfg, seed=seed, fraction=fraction)
    model = build_model(cfg)
    if cfg.get("init_from"):
        # LP-FT (Kumar et al. 2022): start from a trained linear-probe checkpoint, then unfreeze everything
        model.load_state_dict(torch.load(cfg["init_from"].format(seed=seed), map_location="cpu"))
    opt = make_optimizer(model, cfg)
    epochs = cfg["epochs"]
    steps = epochs * len(train_dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, int(cfg.get("warmup_epochs", 1) * len(train_dl))))

    info = {
        "seed": seed, "fraction": fraction, "n_train": len(train_dl.dataset),
        "params": count_params(model), "trainable_params": count_params(model, True),
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump({**cfg, **info}, f, indent=2)
    print(f"{cfg['name']} seed={seed} frac={fraction} n_train={info['n_train']} params={info['params']:,}")

    history, best_acc, best_loss = [], -1.0, float("inf")
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        set_frozen_bn_eval(model, cfg)
        run_loss, n = 0.0, 0
        for x, y in train_dl:
            loss = F.cross_entropy(model(x), y, label_smoothing=cfg.get("label_smoothing", 0.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * len(y)
            n += len(y)

        val_logits, val_y = predict_logits(model, val_dl)
        val_loss = F.cross_entropy(torch.tensor(val_logits), torch.tensor(val_y)).item()
        val_acc = float((val_logits.argmax(1) == val_y).mean())
        history.append({"epoch": epoch, "train_loss": run_loss / n, "val_loss": val_loss, "val_acc": val_acc,
                        "time": round(time.time() - t0, 1)})
        print(f"  ep {epoch:02d}  train_loss {run_loss / n:.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}"
              f"  ({time.time() - t0:.0f}s)")

        # pick by val acc, break ties with val loss
        if val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss):
            best_acc, best_loss = val_acc, val_loss
            torch.save(model.state_dict(), out_dir / "best.pt")
            info["best_epoch"] = epoch

    model.load_state_dict(torch.load(out_dir / "best.pt"))
    val_logits, val_y = predict_logits(model, val_dl)
    test_logits, test_y = predict_logits(model, test_dl)
    np.savez(out_dir / "logits.npz", val_logits=val_logits, val_y=val_y, test_logits=test_logits, test_y=test_y)
    with open(out_dir / "history.json", "w") as f:
        json.dump({"history": history, **info, "train_time_s": round(time.time() - t0, 1)}, f, indent=2)
    test_acc = float((test_logits.argmax(1) == test_y).mean())
    print(f"  best epoch {info['best_epoch']}  val_acc {best_acc:.4f}  test_acc {test_acc:.4f}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_config(args.config, epochs=args.epochs)
    out = args.out or f"runs/main/{cfg['name']}/seed{args.seed}"
    train(cfg, args.seed, args.fraction, out)


if __name__ == "__main__":
    main()
