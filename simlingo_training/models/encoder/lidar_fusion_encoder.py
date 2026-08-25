"""
LiDAR–camera BEV fusion encoder for SimLingo (Transfuser / SeerDrive style).

Pipeline:
    LiDAR BEV histogram [B, C_l, 256, 256] --ResNet-34--> lidar feature tokens
    current front frame [B, 3, H, W]        --ResNet-34--> camera feature tokens
    K learnable queries  --cross-attention-->  [lidar tokens  ⊕  camera tokens]
                                            --> fused tokens  [B, K, lm_hidden_size]

The K fused tokens are injected into the LLM through the existing <MOTION_CONTEXT>
slot (same mechanism the temporal encoder used), in parallel to the independent
InternViT branch. No video / temporal encoder is involved.
"""
from typing import List

import torch
import torch.nn as nn
import timm


class _FusionBlock(nn.Module):
    """Pre-norm cross-attention + MLP block: queries attend to fused KV tokens."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = q + self.cross(self.norm_q(q), kv, kv)[0]
        q = q + self.mlp(self.norm_mlp(q))
        return q


class LidarCameraFusionEncoder(nn.Module):
    """LiDAR-BEV + current-frame fusion → K tokens at the LLM hidden size."""

    def __init__(
        self,
        lm_hidden_size: int,
        num_queries: int = 8,
        lidar_in_channels: int = 1,
        lidar_arch: str = "resnet34",
        image_arch: str = "resnet34",
        image_pretrained: bool = True,
        image_size=(256, 1024),
        dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.image_size = tuple(image_size)

        # LiDAR BEV encoder (1- or 2-channel occupancy histogram → cannot use ImageNet init)
        self.lidar_encoder = timm.create_model(
            lidar_arch, pretrained=False, in_chans=lidar_in_channels, features_only=True
        )
        # Camera encoder for the current frame — independent of the InternViT branch
        self.image_encoder = timm.create_model(
            image_arch, pretrained=image_pretrained, features_only=True
        )

        l_ch = self.lidar_encoder.feature_info[-1]["num_chs"]
        c_ch = self.image_encoder.feature_info[-1]["num_chs"]
        self.lidar_proj = nn.Linear(l_ch, dim)
        self.image_proj = nn.Linear(c_ch, dim)
        self.modality_embed = nn.Parameter(0.02 * torch.randn(2, dim))  # 0=lidar, 1=camera

        self.queries = nn.Parameter(0.02 * torch.randn(1, num_queries, dim))
        self.blocks = nn.ModuleList([_FusionBlock(dim, num_heads) for _ in range(num_layers)])
        self.out_proj = nn.Linear(dim, lm_hidden_size)

    def _to_tokens(self, feat_map: torch.Tensor, proj: nn.Linear, tag: int) -> torch.Tensor:
        # feat_map: [B, Ch, h, w] -> [B, h*w, dim] with modality tag added
        t = feat_map.flatten(2).transpose(1, 2)        # [B, hw, Ch]
        return proj(t) + self.modality_embed[tag]

    def forward(self, lidar_bev: torch.Tensor, camera_image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            lidar_bev:    [B, C_l, 256, 256] float in [0, 1] (BEV occupancy histogram)
            camera_image: [B, 3, H, W] float, ALREADY ImageNet-normalized
                          (it is the same `image_ff_pixel` produced by build_transform =
                          ToTensor + Normalize(IMAGENET_MEAN, IMAGENET_STD)). Do NOT /255
                          or re-normalize — only resize for the ResNet.
        Returns:
            [B, num_queries, lm_hidden_size]
        """
        B = lidar_bev.shape[0]

        # LiDAR branch (histogram already in [0, 1])
        lf = self.lidar_encoder(lidar_bev.float())[-1]          # [B, Cl, hl, wl]

        # Camera branch (its own ResNet — InternViT stays independent). Input is already
        # ImageNet-normalized; just resize to the fixed ResNet input size.
        cam = nn.functional.interpolate(camera_image.float(), size=self.image_size,
                                        mode="bilinear", align_corners=False)
        cf = self.image_encoder(cam)[-1]                        # [B, Cc, hc, wc]

        lt = self._to_tokens(lf, self.lidar_proj, 0)            # [B, Nl, dim]
        ct = self._to_tokens(cf, self.image_proj, 1)            # [B, Nc, dim]
        kv = torch.cat([lt, ct], dim=1)                         # [B, Nl+Nc, dim]

        q = self.queries.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_proj(q)                                 # [B, K, lm_hidden]
