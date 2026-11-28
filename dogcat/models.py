import os
from pathlib import Path

import timm
import torch
from torch import nn


class KerasBaselineCNN(nn.Module):
    """Straight port of the v1 Keras model (legacy/keras_cnn_v1.ipynb):
    2x [conv3x3(32) + relu + maxpool] -> flatten -> dense(128) -> output.
    Kept as-is on purpose so the comparison with v1 is fair."""

    def __init__(self, img_size=64, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, img_size, img_size)).numel()
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_bn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """What I'd build from scratch with what I know now: BN, 4 stages,
    global average pooling instead of a huge flatten+dense (v1 had ~800k
    params in that one dense layer). ~1.2M params."""

    def __init__(self, num_classes=2, width=32, dropout=0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_bn(3, w), nn.MaxPool2d(2),  # one conv at full res, it's the expensive one on CPU
            conv_bn(w, 2 * w), conv_bn(2 * w, 2 * w), nn.MaxPool2d(2),
            conv_bn(2 * w, 4 * w), conv_bn(4 * w, 4 * w), nn.MaxPool2d(2),
            conv_bn(4 * w, 8 * w), conv_bn(8 * w, 8 * w),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(8 * w, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


# timm names -> the checkpoint file that matches timm's default tag for that model.
# These are the same weights timm pulls from the HF hub, just the GitHub release copies,
# which is handy when the hub is blocked (it was on the machine I ran this on).
WEIGHT_FILES = {
    "resnet18": "resnet18_a1_0-d63eafa0.pth",
    "efficientnet_b0": "efficientnet_b0_ra-3dd342df.pth",
    "mobilenetv3_large_100": "mobilenetv3_large_100_ra-f55367f5.pth",
}


def _timm_model(name, pretrained, num_classes, drop_rate):
    kwargs = dict(num_classes=num_classes, drop_rate=drop_rate)
    if not pretrained:
        return timm.create_model(name, pretrained=False, **kwargs)
    wdir = os.environ.get("DOGCAT_WEIGHTS")
    if wdir and name in WEIGHT_FILES and (Path(wdir) / WEIGHT_FILES[name]).exists():
        kwargs["pretrained_cfg_overlay"] = dict(file=str(Path(wdir) / WEIGHT_FILES[name]))
    return timm.create_model(name, pretrained=True, **kwargs)


def build_model(cfg):
    name = cfg["model"]
    if name == "keras_baseline":
        return KerasBaselineCNN(img_size=cfg["img_size"])
    if name == "small_cnn":
        return SmallCNN(width=cfg.get("width", 32), dropout=cfg.get("dropout", 0.3))
    model = _timm_model(name, cfg.get("pretrained", True), 2, cfg.get("dropout", 0.0))
    if cfg.get("freeze_backbone", False):
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def head_parameters(model):
    if hasattr(model, "get_classifier"):
        return list(model.get_classifier().parameters())
    if hasattr(model, "head"):
        return list(model.head.parameters())
    return list(model.classifier.parameters())


def cam_layer(model):
    """Last conv block - where Grad-CAM hooks in."""
    if isinstance(model, (KerasBaselineCNN, SmallCNN)):
        return model.features
    if hasattr(model, "layer4"):  # resnet
        return model.layer4
    if type(model).__name__ == "MobileNetV3":
        # its conv_head runs after global pooling (1x1 map), so hook the last blocks instead
        return model.blocks
    if hasattr(model, "conv_head"):  # efficientnet
        return model.conv_head
    raise ValueError("don't know where to put Grad-CAM for this model")


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def set_frozen_bn_eval(model, cfg):
    # with a frozen backbone (or bn_eval: true) BN keeps the ImageNet running stats
    if cfg.get("freeze_backbone", False) or cfg.get("bn_eval", False):
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
