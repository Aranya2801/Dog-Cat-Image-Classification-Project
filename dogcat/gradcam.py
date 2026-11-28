"""Grad-CAM (Selvaraju et al., 2017). Small on purpose - hooks the last conv
block, weights each channel by its mean gradient, ReLU, upsample."""

import numpy as np
import torch.nn.functional as F

from .models import cam_layer


class GradCAM:
    def __init__(self, model, layer=None):
        self.model = model.eval()
        self.layer = layer or cam_layer(model)
        self.acts = None
        self.grads = None
        self._h = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:  # plain no_grad predictions also pass through here
            out.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, target=None):
        """x: (1, 3, H, W). Returns (cam in [0,1] at HxW, probs)."""
        x = x.clone().requires_grad_(True)  # needed when the backbone is frozen
        logits = self.model(x)
        probs = logits.softmax(1)[0].detach()
        if target is None:
            target = int(probs.argmax())
        self.model.zero_grad()
        logits[0, target].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().numpy(), probs.numpy()

    def remove(self):
        self._h.remove()


def overlay(img_uint8, cam, alpha=0.45):
    import matplotlib

    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    out = (1 - alpha) * img_uint8 / 255.0 + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
