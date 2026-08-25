"""
DeltaTok temporal encoder for SimLingo.

Wraps the (frozen) Bench2Drive-finetuned DeltaTok model: a single frame pair
(F_{t-1}, F_t) ~0.3 s apart is compressed into ONE delta token capturing the
recent inter-frame change. The DeltaTok encoder + DINOv3 backbone are fully frozen
(the finetuned checkpoint provides the delta encoder; DINOv3 is loaded from HF).

Output: [B, 1, 768] (DINOv3 ViT-B hidden dim). Projected to the LLM hidden size by
the downstream tri-modal fusion encoder.

NOTE: the DINOv3 backbone (`facebook/dinov3-vitb16-pretrain-lvd1689m`) is a GATED HF
repo. Set DINOV3_BACKBONE to a local path (e.g. the cache rsynced from the finetune
machine) or provide an HF token with access. The DeltaTok finetuned checkpoint does
NOT contain the backbone weights.
"""
import os
import torch
import torch.nn as nn

from simlingo_training.models.encoder.deltatok_lib.deltatok import DeltaTok
from simlingo_training.models.encoder.deltatok_lib.dinov3 import DINOv3


class DeltaTokEncoder(nn.Module):
    DELTA_DIM = 768   # DINOv3 ViT-B hidden size

    def __init__(
        self,
        ckpt_path: str,
        backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        frame_size: int = 512,
    ):
        super().__init__()
        # Allow overriding the (gated) backbone with a local path via env var.
        backbone_name = os.environ.get("DINOV3_BACKBONE", backbone_name)
        self.frame_size = frame_size

        self.net = DeltaTok(backbone=DINOv3(backbone_name=backbone_name))
        if ckpt_path:
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            missing, unexpected = self.net.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected DeltaTok keys: {unexpected[:5]}"
            assert all("backbone" in k for k in missing), \
                f"non-backbone keys missing from DeltaTok ckpt: {[k for k in missing if 'backbone' not in k][:5]}"

        # Fully frozen, always eval.
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()       # keep frozen DeltaTok + DINOv3 in eval
        return self

    @torch.no_grad()
    def forward(self, frame_pair: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frame_pair: [B, 2, 3, H, W] float in [0, 255] — (F_{t-1}, F_t), H=W=frame_size.
        Returns:
            [B, 1, 768] delta token (normalized).
        """
        feats = self.net.backbone(frame_pair)                 # [B, 2, P, 768]
        rope = self.net._rope(frame_pair)
        z = self.net.encode(feats[:, -2], feats[:, -1], rope)  # [B, 1, 768]
        return z
