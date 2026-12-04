"""Komponen recipe training: EMA bobot, MixUp/CutMix, loss (CE+label smoothing / focal), LR warmup+cosine."""
from __future__ import annotations
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

import config


class ModelEMA:
    """Rata-rata bergerak eksponensial bobot (dan buffer) model; dipakai untuk validasi dan checkpoint."""

    def __init__(self, model: torch.nn.Module, decay: float = config.EMA_DECAY):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad = False
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # warmup: EMA awal tidak menempel ke bobot acak
        for ema_v, v in zip(self.module.state_dict().values(), model.state_dict().values()):
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                ema_v.copy_(v)

    @torch.no_grad()
    def copy_from(self, model: torch.nn.Module) -> None:
        self.module.load_state_dict(model.state_dict())
        self.updates = 0


def mix_batch(images: torch.Tensor, labels: torch.Tensor, rng: np.random.Generator):
    """MixUp atau CutMix (50:50) dengan peluang config.MIX_PROB. Mengembalikan (images, y_a, y_b, lam)."""
    if config.MIX_PROB <= 0 or rng.random() >= config.MIX_PROB or len(labels) < 2:
        return images, labels, labels, 1.0
    perm = torch.randperm(len(labels), device=images.device)
    if rng.random() < 0.5:
        lam = float(rng.beta(config.MIXUP_ALPHA, config.MIXUP_ALPHA))
        mixed = lam * images + (1 - lam) * images[perm]
    else:
        lam = float(rng.beta(config.CUTMIX_ALPHA, config.CUTMIX_ALPHA))
        h, w = images.shape[-2:]
        cut = math.sqrt(1 - lam)
        ch, cw = int(h * cut), int(w * cut)
        cy, cx = int(rng.integers(h)), int(rng.integers(w))
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm][:, :, y1:y2, x1:x2]
        lam = 1 - ((y2 - y1) * (x2 - x1)) / (h * w)  # koreksi lam sesuai luas tempel sebenarnya
    return mixed, labels, labels[perm], lam


def make_loss(kind: str, weights: torch.Tensor | None, smoothing: float = config.LABEL_SMOOTHING,
              gamma: float = config.FOCAL_GAMMA):
    """Loss (logits, target) -> skalar. 'ce' = cross-entropy + label smoothing + class weight; 'focal' = focal loss."""
    if kind not in ('ce', 'focal'):
        raise ValueError(f'Loss tidak dikenal: {kind}')

    def loss_fn(logits, target):
        if kind == 'ce':
            return F.cross_entropy(logits, target, weight=weights, label_smoothing=smoothing)
        ce = F.cross_entropy(logits, target, reduction='none', label_smoothing=smoothing)
        pt = torch.exp(-ce)
        focal = (1 - pt) ** gamma * ce
        if weights is not None:
            w = weights[target]
            return (w * focal).sum() / w.sum()
        return focal.mean()
    return loss_fn


def warmup_cosine(optimizer, total_steps: int, warmup_steps: int, min_factor: float = config.LR_MIN_FACTOR):
    """LR per-step: naik linear selama warmup, lalu cosine turun ke min_factor * lr awal."""
    total_steps = max(total_steps, 1)

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
