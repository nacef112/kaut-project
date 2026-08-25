"""
Inference-only sliding memory bank wrapper for Arc4RCEncoder.

Each call processes T frames (for motion_decoder temporal context) but only
pushes the NEWEST frame's motion_patches into the memory bank. The bank
accumulates up to `memory_len` frames; attention_pool runs over all of them.

Output shape: [B, memory_len * num_queries, hidden_size]
  (vs training: [B, T * num_queries, hidden_size])

Route separation: pass `route_ids` (list of B strings) to reset per-sample
memory when the route changes, identical to Orion's scene_token logic.

Usage:
    enc = Arc4RCEncoderWithMemory(base_encoder, memory_len=20)
    # inference loop over sequential frames:
    for frame, route_id in video_stream:
        out = enc(frame.unsqueeze(0), route_ids=[route_id])
"""

from typing import List, Optional
import torch
import torch.nn as nn

from simlingo_training.models.encoder.arc4rc_encoder import Arc4RCEncoder


class Arc4RCEncoderWithMemory(nn.Module):
    def __init__(self, base_encoder: Arc4RCEncoder, memory_len: int = 20):
        super().__init__()
        self.enc = base_encoder
        self.memory_len = memory_len
        self._memory: Optional[torch.Tensor] = None   # [B, memory_len, P, MOTION_DIM]
        self._route_ids: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def reset_memory(self):
        self._memory = None
        self._route_ids = None

    def _route_mask(self, route_ids: List[str]) -> torch.Tensor:
        """Returns float tensor [B] with 0 where route changed, 1 otherwise."""
        if self._route_ids is None:
            return None
        mask = torch.tensor(
            [float(r == p) for r, p in zip(route_ids, self._route_ids)],
            dtype=torch.float32,
        )
        return mask

    def _apply_mask(self, mask: torch.Tensor) -> None:
        """Zero out memory for batch items whose route changed (like Orion memory_refresh)."""
        if self._memory is None or mask is None:
            return
        # mask: [B] -> [B, 1, 1, 1]
        self._memory = self._memory * mask.to(self._memory.device).view(-1, 1, 1, 1)

    # ------------------------------------------------------------------
    # Frozen forward (backbone + motion_decoder) — mirrors Arc4RCEncoder
    # ------------------------------------------------------------------

    def _run_frozen(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, T, C, H, W] already resized
        Returns:
            motion_patches: [B, T, P, MOTION_DIM]
        """
        B, T = frames.shape[:2]
        backbone_dtype = next(self.enc.backbone.parameters()).dtype
        frames = frames.to(dtype=backbone_dtype)
        with torch.no_grad():
            feats, _ = self.enc.backbone(frames)
        last = feats[-1]
        cam_cls  = last[1][..., self.enc.MOTION_DIM:].unsqueeze(2)
        time_tok = last[2][..., self.enc.MOTION_DIM:].unsqueeze(2)
        patches  = last[0][..., self.enc.MOTION_DIM:]
        tokens = torch.cat([cam_cls, time_tok, patches], dim=2)
        with torch.no_grad():
            motion_out = self.enc.motion_decoder(
                tokens, images=frames, patch_start_idx=2, track_query_idx=T - 1
            )
        return motion_out[:, :, 1:, :]  # [B, T, P, MOTION_DIM]

    # ------------------------------------------------------------------
    # Memory update (Orion-style: prepend newest, truncate to memory_len)
    # ------------------------------------------------------------------

    def _update_memory(self, new_frame: torch.Tensor, route_ids: List[str]) -> None:
        """
        Args:
            new_frame: [B, 1, P, MOTION_DIM] — newest frame's motion_patches
        """
        mask = self._route_mask(route_ids)
        self._apply_mask(mask)

        if self._memory is None:
            B, _, P, D = new_frame.shape
            self._memory = new_frame.new_zeros(B, self.memory_len, P, D)

        # Prepend new frame, drop oldest
        self._memory = torch.cat([new_frame, self._memory], dim=1)[:, : self.memory_len]
        self._route_ids = list(route_ids)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        frames: torch.Tensor,
        route_ids: Optional[List[str]] = None,
    ) -> torch.Tensor:
        """
        Args:
            frames:    [B, T, C, H, W]  — T consecutive frames, newest last
            route_ids: list of B strings identifying the current route/scene;
                       pass None to disable route-based memory reset

        Returns:
            [B, memory_len * num_queries, hidden_size]
        """
        frames = self.enc._resize(frames)

        # Run frozen backbone + motion_decoder on current T frames
        motion_patches = self._run_frozen(frames)          # [B, T, P, 1536]

        # Only the newest frame's features enter the memory bank
        newest = motion_patches[:, -1:, :, :]              # [B, 1, P, 1536]
        self._update_memory(newest, route_ids or [''] * frames.shape[0])

        # Attention-pool over the full memory bank
        B, N, P, D = self._memory.shape
        flat = self._memory.reshape(B * N, P, D)
        pooled = self.enc.attention_pool(flat)             # [B*N, num_queries, 1536]
        pooled = pooled.reshape(B, N * self.enc.num_queries, D)
        return self.enc.projection(pooled)                 # [B, N*num_queries, hidden_size]
