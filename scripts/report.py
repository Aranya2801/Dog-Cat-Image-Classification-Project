"""Collect everything under runs/ into results/*.md tables and docs/figures/*.png.

    python scripts/report.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms as T  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dogcat.data import build_transforms, load_splits  # noqa: E402
from dogcat.gradcam import GradCAM, overlay  # noqa: E402
from dogcat.metrics import mcnemar, reliability_bins, softmax  # noqa: E402
from dogcat.models import build_model  # noqa: E402

RUNS = Path("runs")
RES = Path("results")
FIG = Path("docs/figures")
MODELS = ["keras_baseline", "small_cnn", "resnet18_lp", "resnet18_lpft", "resnet18_lpft_bnfrozen",
          "resnet18_ft", "mobilenetv3_ft", "efficientnet_b0_ft"]
PRETTY = {
    "keras_baseline": "v1 Keras CNN (64px, scratch)",
    "small_cnn": "Small CNN + BN (128px, scratch)",
    "resnet18_lp": "ResNet-18 linear probe",
    "resnet18_lpft": "ResNet-18 LP-FT",
    "resnet18_lpft_bnfrozen": "ResNet-18 LP-FT, BN frozen",
    "mobilenetv3_ft": "MobileNetV3-L fine-tune",
    "resnet18_ft": "ResNet-18 fine-tune",
    "efficientnet_b0_ft": "EfficientNet-B0 fine-tune",
}

COLORS = dict(zip(MODELS, plt.get_cmap("tab10").colors, strict=False))
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load(path):
    with open(path) as f:
        return json.load(f)


def main_table():
    rows, summary = [], {}
    for m in MODELS:
        seeds = sorted((RUNS / "main" / m).glob("seed*"))
        seeds = [s for s in seeds if (s / "metrics.json").exists()]
        if not seeds:
            continue
        mets = [load(s / "metrics.json") for s in seeds]
        hist = [load(s / "history.json") for s in seeds]
        cfg = load(seeds[0] / "config.json")
        acc = np.array([x["test"]["acc"] for x in mets]) * 100
        auc = np.array([x["test"]["auc"] for x in mets])
        ece = np.array([x["test"]["ece"] for x in mets]) * 100
        ece_ts = np.array([x["test_temp_scaled"]["ece"] for x in mets]) * 100
        t = np.mean([h["train_time_s"] for h in hist]) / 60
        ci = mets[0]["test_acc_ci95"]
        summary[m] = dict(acc_mean=acc.mean(), acc_std=acc.std(ddof=1) if len(acc) > 1 else 0.0, n_seeds=len(acc),
                          acc_seeds=acc.tolist(), auc=auc.mean(), ece=ece.mean(), ece_ts=ece_ts.mean(),
                          ci_seed0=[ci[0] * 100, ci[1] * 100], params=cfg["params"],
                          trainable=cfg["trainable_params"], img=cfg["img_size"], train_min=t)
        s = summary[m]
        rows.append(f"| {PRETTY[m]} | {s['params'] / 1e6:.2f}M | {s['img']} | **{s['acc_mean']:.1f}** ± {s['acc_std']:.1f} "
                    f"| {s['ci_seed0'][0]:.1f}–{s['ci_seed0'][1]:.1f} | {s['auc']:.3f} | {s['ece']:.1f} → {s['ece_ts']:.1f} "
                    f"| {s['train_min']:.0f} |")
    head = ("| Model | Params | Input | Test acc % (mean ± sd, 3 seeds) | 95% CI (seed 0) | ROC-AUC | ECE % (raw → temp. scaled) "
            "| Train time (min, 2-core CPU) |\n|---|---|---|---|---|---|---|---|")
    return head + "\n" + "\n".join(rows), summary


def significance():
    out = {}
    pairs = [("resnet18_lp", "resnet18_ft"), ("resnet18_lpft", "resnet18_ft"), ("resnet18_lp", "resnet18_lpft"),
             ("resnet18_lpft", "resnet18_lpft_bnfrozen"), ("resnet18_lp", "resnet18_lpft_bnfrozen"),
             ("resnet18_ft", "efficientnet_b0_ft"),
             ("keras_baseline", "small_cnn"), ("small_cnn", "resnet18_lp")]
    for a, b in pairs:
        fa, fb = RUNS / "main" / a / "seed0/logits.npz", RUNS / "main" / b / "seed0/logits.npz"
        if fa.exists() and fb.exists():
            da, db = np.load(fa), np.load(fb)
            ca = da["test_logits"].argmax(1) == da["test_y"]
            cb = db["test_logits"].argmax(1) == db["test_y"]
            out[f"{a} vs {b}"] = mcnemar(ca, cb)
    return out


def data_efficiency(summary):
    fracs = [0.1, 0.25, 0.5, 1.0]
    table, curves = {}, {}
    for m in ["small_cnn", "resnet18_lp", "resnet18_ft"]:
        accs = []
        for f in fracs:
            p = RUNS / "main" / m / "seed0/metrics.json" if f == 1.0 else RUNS / "data_eff" / m / f"frac{f}/metrics.json"
            accs.append(load(p)["test"]["acc"] * 100 if p.exists() else np.nan)
        curves[m] = accs
    n = []
    for f in fracs:
        p = RUNS / "main/resnet18_lp/seed0" if f == 1.0 else RUNS / "data_eff/resnet18_lp" / f"frac{f}"
        n.append(load(p / "history.json")["n_train"])
    lines = ["| Train images | " + " | ".join(PRETTY[m] for m in curves) + " |", "|---|" + "---|" * len(curves)]
    for i, k in enumerate(n):
        lines.append(f"| {k} | " + " | ".join(f"{curves[m][i]:.1f}" for m in curves) + " |")
        table[k] = {m: curves[m][i] for m in curves}

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for m, mk in zip(curves, "osD", strict=False):
        ax.plot(n, curves[m], marker=mk, color=COLORS[m], label=PRETTY[m])
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(n)
    ax.set_xticklabels(n)
    ax.set_xlabel("training images (balanced, seed 0)")
    ax.set_ylabel("test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "data_efficiency.png")
    plt.close(fig)
    return "\n".join(lines), table


def robustness():
    names = ["noise", "blur", "dark", "jpeg", "low_res"]
    rows, data = [], {}
    for m in MODELS:
        p = RUNS / "main" / m / "seed0/robustness.json"
        if not p.exists():
            continue
        r = load(p)
        data[m] = r
        per = [np.mean([r[f"{c}_{s}"] for s in (1, 2, 3)]) * 100 for c in names]
        drop = (r["clean"] - r["mean_corrupted"]) * 100
        rows.append(f"| {PRETTY[m]} | {r['clean'] * 100:.1f} | " + " | ".join(f"{v:.1f}" for v in per)
                    + f" | {r['mean_corrupted'] * 100:.1f} | {drop:.1f} |")
    head = ("| Model | Clean | Noise | Blur | Dark | JPEG | Low-res | Mean corrupted | Drop |\n"
            "|---|---|---|---|---|---|---|---|---|")

    fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
    for ax, c in zip(axes, names):
        for m in data:
            ax.plot([0, 1, 2, 3], [data[m]["clean"] * 100] + [data[m][f"{c}_{s}"] * 100 for s in (1, 2, 3)],
                    marker=".", color=COLORS[m], label=PRETTY[m])
        ax.set_title(c)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("severity")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test acc (%)")
    axes[-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", bbox_inches="tight")
    plt.close(fig)
    return head + "\n" + "\n".join(rows), data


def reliability(min_count=10):
    show = ["efficientnet_b0_ft", "resnet18_ft", "resnet18_lpft_bnfrozen"]
    fig, axes = plt.subplots(1, len(show), figsize=(9, 3), sharey=True)
    for ax, m in zip(axes, show, strict=True):
        d = np.load(RUNS / "main" / m / "seed0/logits.npz")
        T = load(RUNS / "main" / m / "seed0/metrics.json")["temperature"]
        for logits, lab, mk in [(d["test_logits"], "raw", "o"), (d["test_logits"] / T, f"T = {T:.2f}", "s")]:
            b = [x for x in reliability_bins(softmax(logits), d["test_y"]) if x[3] >= min_count]
            ax.plot([x[1] for x in b], [x[2] for x in b], marker=mk, label=lab)
        ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.8)
        ax.set_title(PRETTY[m], fontsize=8)
        ax.set_xlabel("confidence")
        ax.set_xlim(0.5, 1.0)
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"accuracy (bins with >= {min_count} images)")
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png")
    plt.close(fig)


def curves():
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for m in MODELS:
        p = RUNS / "main" / m / "seed0/history.json"
        if not p.exists():
            continue
        h = load(p)["history"]
        ep = [x["epoch"] for x in h]
        ax = axes[0] if m in ("keras_baseline", "small_cnn") else axes[1]
        ax.plot(ep, [x["val_acc"] * 100 for x in h], marker="." if ax is axes[1] else None, color=COLORS[m])
        axes[2].plot(ep, [x["train_loss"] for x in h], color=COLORS[m], label=PRETTY[m])
    axes[0].set_title("from scratch", fontsize=8)
    axes[1].set_title("ImageNet-pretrained", fontsize=8)
    axes[0].set_ylabel("val acc (%)")
    axes[2].set_ylabel("train loss")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[2].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def _load_model(run):
    cfg = load(run / "config.json")
    cfg["pretrained"] = False
    m = build_model(cfg)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    return m.eval(), cfg


def display(cfg, img):
    """Eval transform without ToTensor/Normalize, so the picture lines up with the CAM."""
    return np.asarray(T.Compose(build_transforms(cfg, False).transforms[:-2])(img))


def gradcam_grid(n_images=6):
    """Same test images through every model, plus the worst mistakes of the best one."""
    models = ["small_cnn", "resnet18_lp", "resnet18_ft", "efficientnet_b0_ft"]
    cfg0 = load(RUNS / "main" / "resnet18_ft/seed0/config.json")
    test = load_splits(cfg0["data_root"], cfg0["split_file"])["test"]
    rng = np.random.default_rng(7)
    idx = list(rng.choice(500, n_images // 2, replace=False)) + list(500 + rng.choice(500, n_images // 2, replace=False))

    fig, axes = plt.subplots(n_images, len(models) + 1, figsize=(1.6 * (len(models) + 1), 1.6 * n_images))
    loaded = {m: _load_model(RUNS / "main" / m / "seed0") for m in models}
    for r, i in enumerate(idx):
        path, label = test[i]
        img = Image.open(path).convert("RGB")
        axes[r, 0].imshow(img.resize((160, 160)))
        axes[r, 0].set_ylabel(["cat", "dog"][label], fontsize=8)
        for c, m in enumerate(models, start=1):
            model, cfg = loaded[m]
            x = build_transforms(cfg, False)(img).unsqueeze(0)
            cam, probs = GradCAM(model)(x)
            shown = display(cfg, img)
            axes[r, c].imshow(overlay(shown, cam))
            axes[r, c].set_title(f"p(dog)={probs[1]:.2f}", fontsize=6, pad=2)
    for c, m in enumerate(["input"] + models):
        axes[0, c].set_title((PRETTY.get(m, m).split("(")[0] + "\n" + axes[0, c].get_title()).strip(), fontsize=6)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "gradcam_grid.png")
    plt.close(fig)

    # most confident mistakes of the best model
    best = "efficientnet_b0_ft"
    d = np.load(RUNS / "main" / best / "seed0/logits.npz")
    p = softmax(d["test_logits"])
    wrong = np.where(p.argmax(1) != d["test_y"])[0]
    wrong = wrong[np.argsort(-p[wrong].max(1))][:8]
    model, cfg = loaded[best]
    fig, axes = plt.subplots(2, len(wrong), figsize=(1.5 * len(wrong), 3.2))
    for c, i in enumerate(wrong):
        path, label = test[i]
        img = Image.open(path).convert("RGB")
        x = build_transforms(cfg, False)(img).unsqueeze(0)
        cam, probs = GradCAM(model)(x)
        shown = display(cfg, img)
        axes[0, c].imshow(shown)
        axes[0, c].set_title(f"true {['cat', 'dog'][label]}\npred {['cat', 'dog'][1 - label]} {probs.max():.2f}", fontsize=6)
        axes[1, c].imshow(overlay(shown, cam))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "worst_errors.png")
    plt.close(fig)
    return [test[i][0] for i in wrong]


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    main_md, summary = main_table()
    sig = significance()
    de_md, de = data_efficiency(summary)
    rob_md, rob = robustness()
    reliability()
    curves()
    errors = gradcam_grid()

    sig_md = "\n".join(f"- {k}: b={v['b']}, c={v['c']}, p={v['p']:.3g}" for k, v in sig.items())
    md = (f"## Main comparison (test = 1000 held-out images)\n\n{main_md}\n\n"
          f"## McNemar tests (seed 0, paired on the same test images)\n\n{sig_md}\n\n"
          f"## Data efficiency (seed 0)\n\n{de_md}\n\n## Robustness (seed 0, mean over 3 severities)\n\n{rob_md}\n")
    (RES / "results.md").write_text(md)
    with open(RES / "summary.json", "w") as f:
        json.dump({"main": summary, "mcnemar": sig, "data_efficiency": de, "robustness": rob,
                   "worst_errors": errors}, f, indent=2, default=float)
    print(md)


if __name__ == "__main__":
    main()
