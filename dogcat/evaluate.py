"""Test-set metrics for a finished run, computed from the saved logits.

    python -m dogcat.evaluate --run runs/main/resnet18_ft/seed0

Temperature is fitted on the val split only, then applied to test.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import bootstrap_ci, classification_metrics, fit_temperature


def evaluate_run(run_dir):
    run_dir = Path(run_dir)
    d = np.load(run_dir / "logits.npz")
    T = fit_temperature(d["val_logits"], d["val_y"])
    test = classification_metrics(d["test_logits"], d["test_y"])
    test_ts = classification_metrics(d["test_logits"] / T, d["test_y"])
    correct = d["test_logits"].argmax(1) == d["test_y"]
    lo, hi = bootstrap_ci(correct)
    out = {
        "test": test,
        "test_acc_ci95": [lo, hi],
        "temperature": T,
        "test_temp_scaled": {"nll": test_ts["nll"], "ece": test_ts["ece"]},
        "val_acc": float((d["val_logits"].argmax(1) == d["val_y"]).mean()),
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    m = evaluate_run(ap.parse_args().run)
    t = m["test"]
    print(f"acc {t['acc']:.4f} [{m['test_acc_ci95'][0]:.3f}, {m['test_acc_ci95'][1]:.3f}]  auc {t['auc']:.4f}  "
          f"ece {t['ece']:.4f} -> {m['test_temp_scaled']['ece']:.4f} (T={m['temperature']:.2f})")


if __name__ == "__main__":
    main()
