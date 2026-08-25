"""
Tri-modal fusion encoder for SimLingo: LiDAR-BEV + DeltaTok motion → LLM motion tokens.

The InternViT (current-frame appearance) branch stays independent and is fused later by
the LLM's own self-attention. This module produces the K+1 "motion" tokens injected via
the <MOTION_CONTEXT> slots:

    LiDAR BEV [B,C,256,256] --ResNet-34--> 64 tokens ─┐
                                                       ├─ K=8 learnable queries (Q-Former,
    DeltaTok  [B,1,768] --proj--> 1 KV token ──────────┘   cross-attend over [BEV ⊕ delta])
                                                                  │  out_proj → 896
                                                       8 scene tokens [B,8,896]
    DeltaTok  [B,1,768] --proj 768→896--> 1 direct delta token [B,1,896]
                                                       ▼
                                          concat → [B, 9, 896]  → <MOTION_CONTEXT>

Rationale: BEV is a dense, redundant occupancy grid → compress with learnable queries
(cross-attention) rather than dumping 64 raw tokens into the small LLM. The delta token is
already compact → inject it directly so the LLM has unfiltered access to recent motion, and
also feed it into the Q-Former KV so the scene queries are motion-aware.
"""
import torch
import torch.nn as nn
import timm

from simlingo_training.models.encoder.lidar_fusion_encoder import _FusionBlock


class TriModalFusionEncoder(nn.Module):
    def __init__(
        self,
        lm_hidden_size: int,
        num_queries: int = 8,
        lidar_in_channels: int = 1,
        delta_dim: int = 768,
        lidar_arch: str = "resnet34",
        dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        lidar_dropout_prob: float = 0.0,
        delta_dropout_prob: float = 0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        # Independent per-modality dropout probabilities (train only, 0.0 = exact no-op).
        self.lidar_dropout_prob = float(lidar_dropout_prob)
        self.delta_dropout_prob = float(delta_dropout_prob)
        self.last_keep = (1.0, 1.0)      # (bev kept frac, delta kept frac) for logging

        # LiDAR BEV occupancy encoder (1- or 2-channel histogram → no ImageNet init)
        self.lidar_encoder = timm.create_model(
            lidar_arch, pretrained=False, in_chans=lidar_in_channels, features_only=True
        )
        l_ch = self.lidar_encoder.feature_info[-1]["num_chs"]

        self.lidar_proj = nn.Linear(l_ch, dim)               # BEV tokens → fusion dim
        self.delta_proj_kv = nn.Linear(delta_dim, dim)       # delta → KV (fusion dim)
        self.delta_proj_direct = nn.Linear(delta_dim, lm_hidden_size)  # delta → direct LLM token
        self.modality_embed = nn.Parameter(0.02 * torch.randn(2, dim))  # 0=bev, 1=delta

        self.queries = nn.Parameter(0.02 * torch.randn(1, num_queries, dim))
        self.blocks = nn.ModuleList([_FusionBlock(dim, num_heads) for _ in range(num_layers)])
        self.out_proj = nn.Linear(dim, lm_hidden_size)

    def forward(self, lidar_bev: torch.Tensor, delta_token: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lidar_bev:   [B, C, 256, 256] float in [0,1] (BEV occupancy histogram)
            delta_token: [B, 1, 768] DeltaTok delta token (frozen, already computed)
        Returns:
            [B, num_queries + 1, lm_hidden_size]  (8 fused scene tokens + 1 direct delta token)
        """
        B = lidar_bev.shape[0]
        delta_token = delta_token.float()

        # ---- INDEPENDENT per-modality dropout (train only) --------------------------------
        # The predictive-fusion dropout withholds BEV+forecast TOGETHER, as one unit. Here each
        # modality is dropped on its own Bernoulli draw, so a sample can see BEV-only,
        # DeltaTok-only, both, or NEITHER. That is the stronger version, and the "neither" case
        # is the point: it is the only configuration in which the target point / command is the
        # sole route information available, so it is what actually forces the TP path to carry
        # signal. Motivation is measured, not assumed -- the converged fusion model was causally
        # blind to the goal (mirroring the target point flipped the predicted turn in 0 of 57
        # turning cases) because the fusion made it redundant.
        # Applied per SAMPLE and train-only; eval always sees both modalities. p=0 => exact no-op,
        # so an existing checkpoint is unaffected.
        keep_l = keep_d = None
        if self.training and (self.lidar_dropout_prob > 0.0 or self.delta_dropout_prob > 0.0):
            dev = lidar_bev.device
            keep_l = (torch.rand(B, device=dev) >= self.lidar_dropout_prob).float().view(B, 1, 1)
            keep_d = (torch.rand(B, device=dev) >= self.delta_dropout_prob).float().view(B, 1, 1)
            self.last_keep = (float(keep_l.mean()), float(keep_d.mean()))

        # LiDAR BEV → tokens
        lf = self.lidar_encoder(lidar_bev.float())[-1]                 # [B, Cl, 8, 8]
        bev_tok = self.lidar_proj(lf.flatten(2).transpose(1, 2)) + self.modality_embed[0]  # [B, 64, dim]
        if keep_l is not None:
            # Zero the CONTENT, not the modality embedding: the query still attends to 64 keys, so
            # the attention pattern is unchanged and only the information is removed. Masking the
            # keys out of the softmax instead would change the token count between train and eval.
            bev_tok = bev_tok * keep_l

        # Delta → KV token (motion-aware scene queries)
        delta_kv = self.delta_proj_kv(delta_token) + self.modality_embed[1]  # [B, 1, dim]
        if keep_d is not None:
            delta_kv = delta_kv * keep_d

        kv = torch.cat([bev_tok, delta_kv], dim=1)                    # [B, 65, dim]
        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv)
        scene = self.out_proj(q)                                      # [B, 8, lm_hidden]

        # Delta → direct token (unfiltered temporal access for the LLM)
        delta_direct = self.delta_proj_direct(delta_token)            # [B, 1, lm_hidden]
        if keep_d is not None:
            # Must use the SAME draw as delta_kv, or a sample could have DeltaTok withheld from
            # the Q-Former while still getting it unfiltered through the direct token -- which
            # would defeat the dropout entirely for the modality it is meant to withhold.
            delta_direct = delta_direct * keep_d

        return torch.cat([scene, delta_direct], dim=1)                # [B, 9, lm_hidden]
