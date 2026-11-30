"""Grad-CAM (Selvaraju dkk., 2017) untuk MobileNetV3-Small torchvision.

Forward dipecah manual: A = features(x) (aktivasi konvolusi terakhir), lalu
y = classifier(flatten(avgpool(A))). Gradien dy_c/dA dihitung langsung terhadap A,
sehingga tetap berlaku walaupun blok backbone dibekukan.
  alpha_k = mean_{i,j} dy_c/dA^k_ij ;  L = ReLU(sum_k alpha_k A^k)
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


def gradcam(model, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
    net = model.network
    with torch.no_grad():
        feats = net.features(x)
    feats = feats.detach().requires_grad_(True)
    with torch.enable_grad():
        logits = net.classifier(torch.flatten(net.avgpool(feats), 1))
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        (grad,) = torch.autograd.grad(logits[0, class_idx], feats)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam.astype(np.float32), class_idx


def overlay(image_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (w, h))), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 1 - alpha, heat, alpha, 0)
