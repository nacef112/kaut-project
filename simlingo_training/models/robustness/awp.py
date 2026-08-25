"""Adversarial Weight Perturbation (AWP) — Wu et al., NeurIPS 2020
("Adversarial Weight Perturbation Helps Robust Generalization").

Each training step we perturb a chosen subset of weights in the loss-ASCENT
direction, take the optimizer step at that perturbed point, then restore the
perturbation. This flattens the weight-loss landscape; combined with the
corruption augmentation (see perturbations.py) it yields robust generalization
to the sensor/actuation corruption distribution without hurting clean driving.

Integration (PyTorch Lightning, AUTOMATIC optimization):
  - `perturb(loss_closure)` runs one extra forward via the closure and gets the
    ascent direction with `torch.autograd.grad` — it does NOT call `.backward()`,
    so it never populates `.grad` and never triggers DDP's gradient all-reduce
    hooks (those fire on `.grad` accumulation). The probe is therefore purely
    local per rank; only Lightning's own backward of the returned loss reduces.
  - `restore()` runs in `on_before_zero_grad`, i.e. AFTER `optimizer.step()`.
    With weights = w+δ at step time, step gives (w+δ) - lr·upd(g); restore
    subtracts δ → w - lr·upd(g) = the clean weights updated by the gradient
    evaluated at the perturbed point (exactly AWP).

DDP correctness: δ is computed from each rank's local gradient so w+δ differs
per rank, but δ is added then subtracted on the SAME rank, and the optimizer
update upd(g) is identical on every rank (g is all-reduced). Hence replicas
re-synchronise exactly after restore.
"""
from typing import Callable, List, Sequence, Tuple

import torch
from torch import nn

# Default: perturb only the input-facing trainable encoders + driving heads
# ("AWP on the gps/lidar entries"). Frozen DeltaTok/DINOv3 (requires_grad=False)
# and the LLM/LoRA (names start with "language_model"/"vision_model") are excluded.
DEFAULT_AWP_MODULES: Tuple[str, ...] = (
    "wp_encoder",               # GPS / waypoint (target_point) input encoder
    "predictive_scene_encoder",  # LiDAR-BEV encoder + DeltaTok forecaster + cross-attn (trainable parts)
    "lidar_fusion_encoder",      # (if a lidar-fusion variant is active)
    "trimodal_fusion_encoder",   # (if a tri-modal variant is active)
    "adaptors.driving",          # route / speed query embeddings + prediction heads
)


class AWP:
    """Adversarial Weight Perturbation helper bound to a (Lightning) module."""

    def __init__(
        self,
        model: nn.Module,
        gamma: float = 0.01,
        module_filter: Sequence[str] = DEFAULT_AWP_MODULES,
        eps: float = 1e-12,
        min_param_dim: int = 2,
    ):
        self.model = model
        self.gamma = float(gamma)
        self.eps = float(eps)
        # None / empty filter => every trainable weight tensor is eligible.
        self.module_filter = tuple(module_filter) if module_filter else None
        self.min_param_dim = int(min_param_dim)
        self._diff: List[Tuple[nn.Parameter, torch.Tensor]] = []  # (param, delta)
        self.perturbed = False
        self.last_norm = 0.0
        self._n_selected = None

    def _selected(self) -> List[nn.Parameter]:
        """Trainable weight tensors matching the module filter."""
        out: List[nn.Parameter] = []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() < self.min_param_dim:          # skip biases / norms / scalars / embeddings(1d)
                continue
            if self.module_filter is not None and not any(s in n for s in self.module_filter):
                continue
            out.append(p)
        if self._n_selected is None:
            self._n_selected = len(out)
        return out

    def num_selected(self) -> int:
        if self._n_selected is None:
            self._selected()
        return self._n_selected or 0

    def perturb(self, loss_closure: Callable[[], torch.Tensor]) -> float:
        """Compute the ascent direction at the current weights and apply it.

        `loss_closure` must run a forward and return a scalar loss connected to
        the selected parameters. Returns the global L2 norm of the applied
        perturbation (0.0 if nothing was perturbed).
        """
        if self.perturbed:          # never stack perturbations
            self.restore()

        params = self._selected()
        if not params:
            return 0.0

        loss = loss_closure()
        if not torch.isfinite(loss):
            return 0.0
        grads = torch.autograd.grad(
            loss, params, retain_graph=False, allow_unused=True
        )

        self._diff = []
        total_sq = 0.0
        with torch.no_grad():
            for p, g in zip(params, grads):
                if g is None:
                    continue
                gnorm = g.norm()
                if not bool(torch.isfinite(gnorm)) or float(gnorm) < self.eps:
                    continue
                # layer-wise relative scaling: ||δ|| ∝ gamma * ||w||
                delta = g.mul(self.gamma * p.norm() / (gnorm + self.eps))
                p.add_(delta)               # ascent: maximize the loss
                self._diff.append((p, delta))
                total_sq += float(delta.norm()) ** 2

        self.perturbed = len(self._diff) > 0
        self.last_norm = total_sq ** 0.5
        return self.last_norm

    @torch.no_grad()
    def restore(self) -> None:
        """Undo the perturbation (idempotent)."""
        for p, delta in self._diff:
            p.sub_(delta)
        self._diff = []
        self.perturbed = False
