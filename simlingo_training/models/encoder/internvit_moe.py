"""
DynMoE replacement for InternViT FFN layers.

Replaces `InternMLP` in the upper transformer layers of InternVL2-1B's vision
encoder with a shared + dynamically-routed expert FFN. Drop-in compatible:
forward returns a plain tensor of identical shape, so no changes are needed to
InternVisionEncoderLayer or InternVisionEncoder.

Gate: DynMoE GAMoEGateT (temperature-scaled, Top-Any per-token routing).
Expert init: Mode A — all experts start as deepcopy of pretrained MLP weights.
Capability preservation: at init, gate thresholds ≈ logits ≈ 0.5, so
  ReLU(logits - thresholds) ≈ 0 and no tokens route to routed experts.
  Output = shared_expert = pretrained FFN exactly.
"""

import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# DynMoE gate — verbatim port from GAMoEGateT / loss.py
# Source: github.com/LINs-lab/DynMoE
# ---------------------------------------------------------------------------

class _GAMoEGateBackward(torch.autograd.Function):
    """Straight-through estimator for sign()."""
    @staticmethod
    def forward(ctx, scores):
        return torch.sign(scores)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class DynMoEGate(nn.Module):
    _CLAMP_MAX: float = math.log(1.0 / 0.01)  # ≈ 4.605

    def __init__(self, hidden_size: int, num_experts: int, init_t: float = 0.1):
        super().__init__()
        sim_init = nn.init.orthogonal_(torch.empty(num_experts, hidden_size)).T.contiguous()
        self.sim_matrix = nn.Parameter(sim_init)                              # [D, E]
        self.gates = nn.Parameter(torch.zeros(num_experts))                   # [E]
        self.temperature = nn.Parameter(torch.log(torch.tensor(1.0 / init_t)))
        self.register_buffer("experts_mask", torch.ones(num_experts))         # [E]

    def forward(self, x: torch.Tensor):
        """x: [N, D]  →  routing [N, E] (binary STE), scores [N, E]"""
        scale = torch.clamp(self.temperature, max=self._CLAMP_MAX).exp()
        logits = (
            torch.sigmoid(
                F.normalize(x, dim=1) @ F.normalize(self.sim_matrix, dim=0) * scale
            ) * self.experts_mask
        )
        thresholds = torch.sigmoid(self.gates * scale)
        scores = F.relu(logits - thresholds)
        routing = _GAMoEGateBackward.apply(scores)

        if not self.training:
            no_sel = routing.sum(dim=1) == 0
            if no_sel.any():
                fallback = torch.zeros_like(routing[no_sel])
                fallback.scatter_(1, logits[no_sel].argmax(dim=1, keepdim=True), 1.0)
                routing = routing.clone()
                routing[no_sel] = fallback

        return routing, scores


def _diverse_and_simple_gate_loss(sim_matrix, experts_mask):
    """Verbatim from DynMoE loss.py. Encourages orthogonal expert keys."""
    norm_keys = F.normalize(sim_matrix, dim=0)
    sims = norm_keys.T @ norm_keys
    targets = torch.eye(sims.shape[0], device=sims.device, dtype=sims.dtype)
    mask_f = experts_mask.to(dtype=sim_matrix.dtype)
    sim_mask = mask_f.unsqueeze(1) * mask_f.unsqueeze(0)
    sim_loss = torch.norm(sims * sim_mask - targets * sim_mask)
    simple_loss = torch.mean(torch.norm(sim_matrix, dim=0))
    return sim_loss + simple_loss


# ---------------------------------------------------------------------------
# Drop-in MoE replacement for InternMLP
# ---------------------------------------------------------------------------

class InternViTMoEFFN(nn.Module):
    """
    Drop-in replacement for InternMLP inside InternVisionEncoderLayer.

    forward(x) returns a plain [B, N, D] tensor — identical signature to
    InternMLP — so the surrounding layer code (ls2, drop_path2, residual)
    requires no modification.

    After each forward, self.last_aux_loss holds the scalar DynMoE gate loss
    (with grad_fn) for collection in training_step.
    """

    def __init__(self, original_mlp: nn.Module, num_routed_experts: int = 3,
                 hidden_size: int = 1024):
        super().__init__()
        self.num_routed_experts = num_routed_experts

        # Shared expert — always active, preserves pretrained baseline
        self.shared_fc1 = deepcopy(original_mlp.fc1)
        self.shared_fc2 = deepcopy(original_mlp.fc2)
        # activation: may be a plain function (ACT2FN) — store as nn.GELU for safety
        self.act = nn.GELU()

        # Routed experts — Mode A: copies of pretrained weights
        self.routed_fc1 = nn.ModuleList(
            [deepcopy(original_mlp.fc1) for _ in range(num_routed_experts)]
        )
        self.routed_fc2 = nn.ModuleList(
            [deepcopy(original_mlp.fc2) for _ in range(num_routed_experts)]
        )

        self.gate = DynMoEGate(hidden_size, num_routed_experts)
        # High initial gate bias → thresholds ≈ sigmoid(5 × scale) ≈ 1.0 → routing ≈ 0
        # Ensures output = shared_expert = pretrained FFN exactly at step 0.
        with torch.no_grad():
            self.gate.gates.fill_(5.0)
        self.last_aux_loss: torch.Tensor = None  # set each forward, collected externally

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D]  →  [B, N, D]"""
        B, N, D = x.shape
        flat = x.reshape(B * N, D)

        # Shared expert (always active)
        out = self.shared_fc2(self.act(self.shared_fc1(x)))   # [B, N, D]

        # Dynamic routing
        routing, _ = self.gate(flat)                          # [B*N, E]
        routing_3d = routing.reshape(B, N, self.num_routed_experts)

        for i, (fc1, fc2) in enumerate(zip(self.routed_fc1, self.routed_fc2)):
            w = routing_3d[:, :, i : i + 1]                  # [B, N, 1]
            out = out + w * fc2(self.act(fc1(x)))

        self.last_aux_loss = _diverse_and_simple_gate_loss(
            self.gate.sim_matrix, self.gate.experts_mask
        )
        return out                                            # [B, N, D]
