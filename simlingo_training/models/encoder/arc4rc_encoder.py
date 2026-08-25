import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 16, num_queries: int = 4):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, num_queries, embed_dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))

    def forward(self, x):
        B = x.size(0)
        q = self.probe.expand(B, -1, -1)
        out, _ = self.attn(q, x, x)
        out = self.norm1(out + q)
        out = self.norm2(out + self.mlp(out))
        return out


class Arc4RCEncoder(nn.Module):
    TARGET_LONG_EDGE = 448
    PATCH_SIZE = 14
    MOTION_DIM = 1536

    def __init__(self, pretrained, lm_hidden_size, num_frames=5, num_queries=4):
        super().__init__()
        self.num_frames = num_frames
        self.num_queries = num_queries
        from arc.models.arc.arc import Arc
        from arc.dust3r.utils.misc import freeze_all_params
        arc_model = Arc.from_pretrained(pretrained)
        self.backbone = arc_model.backbone
        self.motion_decoder = arc_model.motion_decoder
        freeze_all_params([self.backbone, self.motion_decoder])
        self.backbone.eval()
        self.motion_decoder.eval()
        self.attention_pool = AttentionPooling(embed_dim=self.MOTION_DIM, num_heads=16, num_queries=num_queries)
        self.projection = nn.Linear(self.MOTION_DIM, lm_hidden_size)

    def _resize(self, frames):
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W).float() / 255.0
        scale = self.TARGET_LONG_EDGE / max(H, W)
        new_H = max(round(H * scale / self.PATCH_SIZE) * self.PATCH_SIZE, self.PATCH_SIZE)
        new_W = max(round(W * scale / self.PATCH_SIZE) * self.PATCH_SIZE, self.PATCH_SIZE)
        x = F.interpolate(x, size=(new_H, new_W), mode='bilinear', align_corners=False)
        return x.reshape(B, T, C, new_H, new_W)

    def forward(self, frames):
        frames = self._resize(frames)
        B, T = frames.shape[:2]
        backbone_dtype = next(self.backbone.parameters()).dtype
        frames = frames.to(dtype=backbone_dtype)
        with torch.no_grad():
            feats, _ = self.backbone(frames)
        last = feats[-1]
        cam_cls  = last[1][..., self.MOTION_DIM:].unsqueeze(2)
        time_tok = last[2][..., self.MOTION_DIM:].unsqueeze(2)
        patches  = last[0][..., self.MOTION_DIM:]
        tokens = torch.cat([cam_cls, time_tok, patches], dim=2)
        with torch.no_grad():
            motion_out = self.motion_decoder(tokens, images=frames, patch_start_idx=2, track_query_idx=T - 1)
        motion_patches = motion_out[:, :, 1:, :]
        P = motion_patches.shape[2]
        flat = motion_patches.reshape(B * T, P, self.MOTION_DIM)
        pooled = self.attention_pool(flat)
        pooled = pooled.reshape(B, T * self.num_queries, self.MOTION_DIM)
        return self.projection(pooled)
