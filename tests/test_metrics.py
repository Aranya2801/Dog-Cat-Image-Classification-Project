import numpy as np

from dogcat.metrics import bootstrap_ci, ece, fit_temperature, mcnemar, softmax


def test_ece_zero_when_confidence_matches_accuracy():
    # 80% confident everywhere and right 80% of the time
    probs = np.tile([0.2, 0.8], (100, 1))
    labels = np.array([1] * 80 + [0] * 20)
    assert ece(probs, labels) < 1e-9


def test_ece_overconfident():
    probs = np.tile([0.01, 0.99], (100, 1))
    labels = np.array([1] * 50 + [0] * 50)
    assert abs(ece(probs, labels) - 0.49) < 1e-6


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, size=(4000, 2))
    labels = np.array([rng.choice(2, p=p) for p in softmax(true_logits)])
    T = fit_temperature(true_logits * 3.0, labels)  # model is 3x overconfident
    assert abs(T - 3.0) < 0.3


def test_bootstrap_ci_contains_mean():
    correct = np.array([1] * 90 + [0] * 10, dtype=float)
    lo, hi = bootstrap_ci(correct)
    assert lo < 0.9 < hi


def test_mcnemar_identical_models():
    a = np.array([True, False, True, True])
    assert mcnemar(a, a)["p"] == 1.0
