"""
Single-horizon DeltaTok FORECAST -> InternViT gated residual fusion.

DeltaTok is used for what it is built for: **forecasting the future frame**. The frozen DeltaTok
tokenizer + a small trainable Predictor forecast the next delta token from the PAST z-tokens only,
and the frozen decoder turns it into predicted FUTURE-frame patch features:

    frames [B,T,3,512,512] --DINOv3(frozen)--> z [B,T,768], y [B,T,1024,768]
    z --Predictor(trainable)--> z_hat [B,1,768]          # blind: past z-tokens only
    future_emb = decode(z_hat, y[:,-1])                  # [B,1024,768] predicted next frame

Fusion into SimLingo (InternViT is the QUERY, so it stays the main representation and the token
count never changes -- no dilution of the sparse goal signal):

    kv    = future_emb - y[:,-1]                          # RESIDUAL: "what is about to CHANGE"
    fused = intern + tanh(alpha) * gate * xattn(intern, kv)      alpha init 0 => identity at init

Why the RESIDUAL and not `future_emb` itself: `future_emb` is decoded *from* `y[:,-1]`, i.e. it
contains the CURRENT frame, which InternViT already encodes. Feeding it raw would re-inject that
redundancy -- which is exactly what made the DINOv3-on-the-same-frame fusion a null result
(paired ablation: 48.3% win rate, |t|<2). The residual is the genuinely new information.

Frozen: DeltaTok tokenizer + its DINOv3 backbone (enforced by DeltaForecaster).
Trainable: the Predictor (no pretrained weights exist for it) + this module's adapter
(kv_projector, intern_query_projection, cross_attention, output_projection, gate_mlp, alpha).
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn

from simlingo_training.models.encoder.predictive_fusion_encoder import DeltaForecaster


class DeltaForecastFusion(nn.Module):
    def __init__(
        self,
        lm_hidden_size: int = 896,
        delta_dim: int = 768,
        dim: int = 512,
        num_heads: int = 8,
        deltatok_ckpt: str = "",
        backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        predictor_layers: int = 6,
        predictor_heads: int = 12,
        gate_hidden: int = 224,
        kv_residual: bool = True,
    ):
        super().__init__()
        self.lm_hidden_size = lm_hidden_size
        self.kv_residual = kv_residual

        # Frozen DeltaTok tokenizer + trainable Predictor (single horizon => num_horizons=0).
        self.forecaster = DeltaForecaster(
            ckpt_path=deltatok_ckpt,
            backbone_name=backbone_name,
            predictor_num_hidden_layers=predictor_layers,
            predictor_num_heads=predictor_heads,
            num_horizons=0,
        )

        # Trainable adapter.
        self.kv_projector = nn.Linear(delta_dim, dim)
        self.intern_query_projection = nn.Linear(lm_hidden_size, dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.output_projection = nn.Linear(dim, lm_hidden_size)

        self.layer_norm_intern = nn.LayerNorm(lm_hidden_size)
        self.layer_norm_update = nn.LayerNorm(lm_hidden_size)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * lm_hidden_size, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )

        # Zero-init residual coefficient => exact identity at initialisation.
        self.alpha = nn.Parameter(torch.zeros(1))

        self.last_stats: dict = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.forecaster.net.eval()      # tokenizer + DINOv3 stay frozen/eval
        return self

    def encode_kv(
        self,
        frames: torch.Tensor,
        future_frame: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            frames:       [B, T, 3, S, S] past context frames (F_{t-T+1}..F_t), RAW float 0..255.
            future_frame: [B, 1, 3, S, S] real F_{t+1} — TRAIN ONLY, for the aux world-model target.
                          Never required at inference (the Predictor rolls forward from past z alone).
        Returns:
            kv [B, 1024, delta_dim], z_hat, z_target
        """
        assert frames.dim() == 5, f"frames must be [B,T,3,S,S], got {tuple(frames.shape)}"
        assert frames.shape[1] >= 2, f"need >=2 context frames, got T={frames.shape[1]}"

        future_emb, z_hat, z_target = self.forecaster(
            frames, future_frame=future_frame, return_aux=return_aux
        )                                                   # future_emb: [B, 1024, 768]

        if self.kv_residual:
            # Anchor = current-frame patch features (recomputed frozen; cheap vs a grad path).
            with torch.no_grad():
                anchor = self.forecaster.net.backbone(frames[:, -1:])[:, 0]   # [B, 1024, 768]
            kv = future_emb - anchor.to(future_emb.dtype)
        else:
            kv = future_emb
        return kv, z_hat, z_target

    def forward(self, intern_tokens: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """
        Args:
            intern_tokens: [B, N_i, lm_hidden_size]  InternViT tokens (already at LLM width)
            kv:            [B, N_d, delta_dim]       forecast-residual key/value
        Returns:
            [B, N_i, lm_hidden_size] — identical shape to `intern_tokens`.
        """
        assert intern_tokens.dim() == 3, f"intern must be [B,N,C], got {tuple(intern_tokens.shape)}"
        assert kv.dim() == 3, f"kv must be [B,N_d,D], got {tuple(kv.shape)}"
        assert intern_tokens.shape[-1] == self.lm_hidden_size
        assert intern_tokens.shape[0] == kv.shape[0], "batch mismatch intern vs kv"

        in_dtype = intern_tokens.dtype
        work_dtype = self.kv_projector.weight.dtype
        x = intern_tokens.to(work_dtype)

        kv_tok = self.kv_projector(kv.to(work_dtype))
        query = self.intern_query_projection(x)
        update, _ = self.cross_attention(
            query=query, key=kv_tok, value=kv_tok, need_weights=False
        )
        update = self.output_projection(update)

        gate = torch.sigmoid(self.gate_mlp(
            torch.cat([self.layer_norm_intern(x), self.layer_norm_update(update)], dim=-1)
        ))                                                   # [B, N_i, 1]

        a = torch.tanh(self.alpha)
        # Cast the residual back so that at init (a == 0) the update is EXACTLY zero and the
        # output is bitwise identical to intern_tokens.
        fused = intern_tokens + (a * gate * update).to(in_dtype)
        assert fused.shape == intern_tokens.shape

        with torch.no_grad():
            i_norm = intern_tokens.float().norm(dim=-1).mean()
            u_norm = (a * gate * update).float().norm(dim=-1).mean()
            self.last_stats = {
                "delta_fusion/tanh_alpha": a.detach().float().item(),
                "delta_fusion/gate_mean": gate.detach().float().mean().item(),
                "delta_fusion/norm_ratio": (u_norm / i_norm.clamp_min(1e-6)).item(),
                "delta_fusion/kv_norm": kv.detach().float().norm(dim=-1).mean().item(),
            }
        return fused
