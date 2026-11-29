"""
models/ema.py
-------------
Single Responsibility: maintain an exponential moving average of a
model's weights.

Why this exists here: the 7-seed server sweep showed val AP@0.5
bouncing between ~0.2 and ~0.4 from one epoch to the next, which means
the "best" checkpoint was partly decided by which epoch happened to
land on a lucky fluctuation. An EMA model averages weights over a
trailing window of optimisation steps, so it sits near the centre of
that noise instead of on a random spike -- steadier validation curves,
a less arbitrary best_ap.pt, and usually a small accuracy gain
(standard practice since YOLOv5 / Mean Teacher).

The averaged copy is what gets validated and saved: it is the model
you would deploy.
"""

import copy
import math

import torch
import torch.nn as nn


class ModelEMA:
    """
    Exponential moving average of model parameters AND buffers
    (BatchNorm running statistics are buffers -- averaging them too is
    what keeps the shadow model's normalisation consistent with its
    averaged weights).

    Args:
        model (nn.Module): The live model being optimised. Deep-copied once; never trained.
        decay (float): Target smoothing factor. The averaging window is roughly
            1 / (1 - decay) optimisation steps -- at 0.999 and ~93 steps
            per epoch that is ~11 epochs of history, which suits runs whose
            AP peaks around epoch 20-40. Raise it for longer runs.
        warmup (int): Steps over which the effective decay ramps up from 0 to
            `decay`. Without this the average stays anchored to the random
            initialisation for the first few hundred steps.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: int = 500):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self.decay = decay
        self.warmup = max(int(warmup), 1)
        self.updates = 0

    def current_decay(self) -> float:
        """Warmup-ramped decay for the current step count."""
        return self.decay * (1.0 - math.exp(-self.updates / self.warmup))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Pull the shadow weights one step toward the live model."""
        self.updates += 1
        d = self.current_decay()
        live = model.state_dict()
        for key, shadow in self.module.state_dict().items():
            if shadow.dtype.is_floating_point:
                shadow.mul_(d).add_(live[key].detach(), alpha=1.0 - d)
            else:
                # Integer buffers (e.g. num_batches_tracked) cannot be
                # averaged -- copy them so the shadow stays coherent.
                shadow.copy_(live[key])
