import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class AdaLayerNorm(nn.Module):
    """Adaptive LayerNorm: normalise then modulate with (scale, shift) from a conditioning vector."""

    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, 2 * dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(c).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


# ---------------------------------------------------------------------------
# Deformable temporal attention (new, replaces full cross-attention in MotionHead)
# ---------------------------------------------------------------------------

class DeformableTemporalCrossAttention(nn.Module):
    """
    Deformable cross-attention over T frames of 2D DINOv2 patch feature maps.

    For each of T*Q queries, predicts K spatial sampling offsets per source frame
    and aggregates features at those locations via F.grid_sample (bilinear, no CUDA ext).

    Complexity: O(TQ × TK) vs O(TQ × TP) for full cross-attention.
    Example (T=10, Q=4, K=4, P=576): 160 vs 57 600 attention scores.

    The sampling offsets are zero-initialised so all queries start from the image
    centre and spread to informative (dynamic) regions during training.
    """

    def __init__(self, dim: int, num_frames: int, num_ref_points: int = 4):
        super().__init__()
        self.T = num_frames
        self.K = num_ref_points

        # Offset MLP: zero-init final layer so offsets start at 0 (image centre)
        self.sampling_offsets = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, num_frames * num_ref_points * 2),
        )
        nn.init.zeros_(self.sampling_offsets[-1].weight)
        nn.init.zeros_(self.sampling_offsets[-1].bias)

        # Attention weights over all T*K sample points for each query
        self.attention_weights = nn.Linear(dim, num_frames * num_ref_points)

        self.value_proj  = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)

    def forward(self, q: torch.Tensor, patch_maps: torch.Tensor) -> torch.Tensor:
        """
        q:          [B, T*Q, D]
        patch_maps: [B, T, D, H_p, W_p]
        Returns:    [B, T*Q, D]
        """
        B, TQ, D = q.shape
        T, K = self.T, self.K
        H_p = patch_maps.shape[-2]
        W_p = patch_maps.shape[-1]

        # Sampling offsets: tanh → [-1, 1] (covers full feature map)
        offsets = self.sampling_offsets(q)                      # [B, TQ, T*K*2]
        offsets = offsets.reshape(B, TQ, T, K, 2).tanh()       # [B, TQ, T, K, 2]

        # Attention weights: softmax jointly over all T*K samples per query
        weights = (
            self.attention_weights(q)                           # [B, TQ, T*K]
            .reshape(B, TQ, T * K)
            .softmax(dim=-1)
            .reshape(B, TQ, T, K)
        )

        # Value projection applied to all T feature maps at once
        V_flat = patch_maps.permute(0, 1, 3, 4, 2).reshape(B * T, H_p * W_p, D)
        V_proj = self.value_proj(V_flat).reshape(B, T, H_p, W_p, D)
        V_map  = V_proj.permute(0, 1, 4, 2, 3)                 # [B, T, D, H_p, W_p]

        # Aggregate: loop over T source frames (T=10 grid_sample calls)
        output = q.new_zeros(B, TQ, D)
        for t_src in range(T):
            src_feat = V_map[:, t_src].float()                  # [B, D, H_p, W_p]

            # Sampling grid for this source frame: [B, TQ*K, 1, 2]
            locs = offsets[:, :, t_src, :, :].reshape(B, TQ * K, 1, 2).float()

            # Bilinear sampling
            sampled = F.grid_sample(
                src_feat, locs,
                mode='bilinear', padding_mode='border', align_corners=False,
            ).squeeze(-1).permute(0, 2, 1)                      # [B, TQ*K, D]
            sampled = sampled.to(q.dtype).reshape(B, TQ, K, D)

            # Weighted accumulation over K points
            output = output + (weights[:, :, t_src, :].unsqueeze(-1) * sampled).sum(2)

        return self.output_proj(output)


class DeformableMotionBlock(nn.Module):
    """
    Deformable cross-attention → AdaLN + self-attention → AdaLN + MLP → AdaLN.
    Drops full cross-attention O(TQ×TP) in favour of deformable sampling O(TQ×TK).
    """

    def __init__(self, dim: int, num_heads: int, cond_dim: int,
                 num_frames: int, num_ref_points: int = 4):
        super().__init__()
        self.deform_cross = DeformableTemporalCrossAttention(dim, num_frames, num_ref_points)
        self.adaln_cross  = AdaLayerNorm(dim, cond_dim)
        self.self_attn    = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.adaln_self   = AdaLayerNorm(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )
        self.adaln_mlp = AdaLayerNorm(dim, cond_dim)

    def forward(self, q: torch.Tensor, patch_maps: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        # q:          [B, T*Q, D]
        # patch_maps: [B, T, D, H_p, W_p]
        # cond:       [B, T*Q, D]  AdaLN conditioning (frame CLS token)
        attn_out = self.deform_cross(q, patch_maps)
        q = self.adaln_cross(q + attn_out, cond)
        attn_out, _ = self.self_attn(q, q, q)
        q = self.adaln_self(q + attn_out, cond)
        q = self.adaln_mlp(q + self.mlp(q), cond)
        return q


class DeformableMotionHead(nn.Module):
    """
    T*Q learnable queries selectively sample K spatial locations from each of T frames.
    Focuses on temporally dynamic (non-redundant) regions; background patches are
    naturally downweighted as offsets learn to point to changing regions.

    Output shape identical to MotionHead: [B, T*Q, dim]
    """

    def __init__(self, dim: int, num_heads: int, num_queries: int,
                 num_frames: int, num_ref_points: int = 4, num_layers: int = 2):
        super().__init__()
        self.num_queries = num_queries
        self.num_frames  = num_frames
        self.queries = nn.Parameter(torch.randn(1, num_frames * num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([
            DeformableMotionBlock(dim, num_heads, cond_dim=dim,
                                   num_frames=num_frames, num_ref_points=num_ref_points)
            for _ in range(num_layers)
        ])

    def forward(self, patch_maps: torch.Tensor, cls_tokens: torch.Tensor) -> torch.Tensor:
        """
        patch_maps: [B, T, D, H_p, W_p]
        cls_tokens: [B, T, D]
        Returns:    [B, T*Q, D]
        """
        B = patch_maps.shape[0]
        T, Q = self.num_frames, self.num_queries

        cond = cls_tokens.unsqueeze(2).expand(-1, -1, Q, -1).reshape(B, T * Q, -1)
        q = self.queries.expand(B, -1, -1)
        for block in self.blocks:
            q = block(q, patch_maps, cond)
        return q


# ---------------------------------------------------------------------------
# Original full cross-attention head (kept for backward compatibility / ablation)
# ---------------------------------------------------------------------------

class MotionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, cond_dim: int):
        super().__init__()
        self.cross_attn  = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.adaln_cross = AdaLayerNorm(dim, cond_dim)
        self.self_attn   = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.adaln_self  = AdaLayerNorm(dim, cond_dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )
        self.adaln_mlp = AdaLayerNorm(dim, cond_dim)

    def forward(self, q, kv, cond):
        attn_out, _ = self.cross_attn(q, kv, kv)
        q = self.adaln_cross(q + attn_out, cond)
        attn_out, _ = self.self_attn(q, q, q)
        q = self.adaln_self(q + attn_out, cond)
        q = self.adaln_mlp(q + self.mlp(q), cond)
        return q


class MotionHead(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_queries: int,
                 num_frames: int, num_layers: int = 2):
        super().__init__()
        self.num_queries = num_queries
        self.num_frames  = num_frames
        self.queries = nn.Parameter(torch.randn(1, num_frames * num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([
            MotionBlock(dim, num_heads, cond_dim=dim) for _ in range(num_layers)
        ])

    def forward(self, patches: torch.Tensor, cls_tokens: torch.Tensor) -> torch.Tensor:
        B, T, Q = cls_tokens.size(0), self.num_frames, self.num_queries
        cond = cls_tokens.unsqueeze(2).expand(-1, -1, Q, -1).reshape(B, T * Q, -1)
        q = self.queries.expand(B, -1, -1)
        for block in self.blocks:
            q = block(q, patches, cond)
        return q


# ---------------------------------------------------------------------------
# Main encoder
# ---------------------------------------------------------------------------

class DINOv2BEncoder(nn.Module):
    """
    Temporal encoder: DINOv2-B backbone + MotionHead (deformable or full cross-attn).

    With use_deformable_attention=True (default):
      - Each motion query samples K offset locations per source frame via F.grid_sample
      - Focuses attention on dynamic regions; static background tokens are suppressed
      - 360× fewer attention scores than full cross-attention (TQ×TK vs TQ×TP)

    With use_deformable_attention=False:
      - Original full cross-attention MotionHead (used for backward compat / ablation)

    Output: [B, T * num_queries, lm_hidden_size]  (identical shape in both modes)
    """

    MOTION_DIM       = 768
    PATCH_SIZE       = 14
    TARGET_LONG_EDGE = 448

    def __init__(self, pretrained: str, lm_hidden_size: int,
                 num_frames: int = 5, num_queries: int = 4,
                 unfreeze_last_n_layers: int = 3, motion_head_layers: int = 2,
                 num_ref_points: int = 4,
                 use_deformable_attention: bool = True):
        super().__init__()
        self.num_frames  = num_frames
        self.num_queries = num_queries
        self.use_deformable_attention = use_deformable_attention

        self.backbone = AutoModel.from_pretrained(pretrained)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze_last_n_layers > 0:
            for layer in self.backbone.encoder.layer[-unfreeze_last_n_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True

        if use_deformable_attention:
            self.motion_head = DeformableMotionHead(
                dim           = self.MOTION_DIM,
                num_heads     = 12,
                num_queries   = num_queries,
                num_frames    = num_frames,
                num_ref_points= num_ref_points,
                num_layers    = motion_head_layers,
            )
        else:
            self.motion_head = MotionHead(
                dim        = self.MOTION_DIM,
                num_heads  = 12,
                num_queries= num_queries,
                num_frames = num_frames,
                num_layers = motion_head_layers,
            )

        self.projection = nn.Linear(self.MOTION_DIM, lm_hidden_size)

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W).float() / 255.0
        scale = self.TARGET_LONG_EDGE / max(H, W)
        new_H = max(round(H * scale / self.PATCH_SIZE) * self.PATCH_SIZE, self.PATCH_SIZE)
        new_W = max(round(W * scale / self.PATCH_SIZE) * self.PATCH_SIZE, self.PATCH_SIZE)
        x = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)
        return x.reshape(B, T, C, new_H, new_W)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, T, C, H, W]  uint8 or float consecutive front-camera frames
        Returns:
            [B, T * num_queries, lm_hidden_size]
        """
        frames = self._resize(frames)
        B, T, C, H, W = frames.shape
        flat = frames.reshape(B * T, C, H, W).to(dtype=next(self.backbone.parameters()).dtype)

        out        = self.backbone(flat)
        hidden     = out.last_hidden_state                          # [B*T, P+1, 768]
        cls_flat   = hidden[:, 0]                                   # [B*T, 768]
        patch_flat = hidden[:, 1:]                                  # [B*T, P, 768]

        cls_tokens = cls_flat.reshape(B, T, self.MOTION_DIM)       # [B, T, 768]

        if self.use_deformable_attention:
            H_p = H // self.PATCH_SIZE
            W_p = W // self.PATCH_SIZE
            # DINOv2 patches are in row-major (raster) order → safe to reshape to 2D grid
            patches_2d = (
                patch_flat
                .reshape(B, T, H_p, W_p, self.MOTION_DIM)
                .permute(0, 1, 4, 2, 3)                             # [B, T, D, H_p, W_p]
            )
            motion = self.motion_head(patches_2d, cls_tokens)
        else:
            P      = patch_flat.shape[1]
            patches = patch_flat.reshape(B, T * P, self.MOTION_DIM) # [B, T*P, 768]
            motion  = self.motion_head(patches, cls_tokens)

        return self.projection(motion)                              # [B, T*Q, lm_hidden]
