import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, labels, n_bins=15):
    """Expected calibration error with equal-width confidence bins (Guo et al. 2017)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def reliability_bins(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(((lo + hi) / 2, float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return rows


def nll(probs, labels):
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean())


def classification_metrics(logits, labels):
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    return {
        "acc": float((pred == labels).mean()),
        "f1": float(f1_score(labels, pred)),
        "auc": float(roc_auc_score(labels, probs[:, 1])),
        "nll": nll(probs, labels),
        "ece": ece(probs, labels),
    }


def bootstrap_ci(correct, n_boot=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(correct)
    stats = correct[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def mcnemar(correct_a, correct_b):
    """Exact-ish McNemar test (chi2 with continuity correction) on paired predictions."""
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    if b + c == 0:
        return {"b": b, "c": c, "p": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(stat / 2))  # chi2 with 1 dof survival function
    return {"b": b, "c": c, "p": float(p)}


def fit_temperature(logits, labels, iters=200):
    """Temperature scaling on held-out logits. One scalar, LBFGS on NLL."""
    lg = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())
