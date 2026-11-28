import pytest
import torch

from dogcat.gradcam import GradCAM
from dogcat.models import KerasBaselineCNN, build_model, count_params


def test_keras_baseline_matches_v1_param_count():
    # Keras summary of the v1 notebook model: 813,217 params with 1 sigmoid output.
    # Here the output is 2 logits, which adds 129 (128 weights + 1 bias).
    assert count_params(KerasBaselineCNN(64)) == 813_217 + 129


@pytest.mark.parametrize("name,size", [("keras_baseline", 64), ("small_cnn", 96)])
def test_scratch_models_forward(name, size):
    m = build_model({"model": name, "img_size": size, "width": 8})
    assert m(torch.randn(2, 3, size, size)).shape == (2, 2)


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0", "mobilenetv3_large_100"])
def test_timm_models_forward(name):
    m = build_model({"model": name, "pretrained": False, "img_size": 96})
    assert m(torch.randn(1, 3, 96, 96)).shape == (1, 2)


def test_freeze_backbone_leaves_only_head_trainable():
    m = build_model({"model": "resnet18", "pretrained": False, "freeze_backbone": True, "img_size": 96})
    assert count_params(m, trainable_only=True) == 512 * 2 + 2


@pytest.mark.parametrize("name", ["small_cnn", "resnet18", "efficientnet_b0", "mobilenetv3_large_100"])
def test_gradcam_shape_and_range(name):
    m = build_model({"model": name, "pretrained": False, "img_size": 96, "width": 8})
    cam, probs = GradCAM(m)(torch.randn(1, 3, 96, 96))
    assert cam.shape == (96, 96)
    assert 0.0 <= cam.min() and cam.max() <= 1.0
    assert abs(probs.sum() - 1) < 1e-5
