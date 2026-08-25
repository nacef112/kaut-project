"""Sensor / actuation corruption suite for robustness training + (later) eval.

Train-time augmentation: `apply_corruptions(driving_input, ...)` returns a NEW
`DrivingInput` with a random subset of corruptions applied (each independently,
per sample, with prob `prob`; severities sampled from the configured settings).
Clean samples are kept in the mix so clean-condition driving is preserved.

Corruption table (user spec):
  GPS localization noise   σ = 5 m, 15 m        -> additive Gaussian on target_point (GPS)
  Inference latency        100/200/500 ms       -> EVAL-only FIFO `LatencyBuffer` (control delay)
  Burst frame drop         20 / 60 ticks        -> freeze last delta frame (F_t := F_{t-1});
                                                    EVAL-only `FrozenFrameHolder` for camera stream
  Partial observation      50% / 80%            -> random rectangular camera/delta occlusion
  Speed noise              η∼N(0.5,.2²)/N(.2,.2²) -> multiplicative ego-speed noise
  LiDAR jitter (added)     —                    -> random spatial roll + cell dropout on lidar_bev

DrivingInput fields touched:
  camera_images  [B,T,N,C,H,W] uint8 [0,255]
  vehicle_speed  [B,S] float32 (m/s)
  target_point   [B,2,2] float32 (two ego-frame GPS waypoints: current+next, meters)
  lidar_bev      [B,C,256,256] float [0,1]
  delta_frames   [B,2,3,S,S] float (DeltaTok frame pair)
"""
from collections import deque
from typing import Optional, Sequence, Tuple

import torch

from simlingo_training.utils.custom_types import DrivingInput


# --------------------------------------------------------------------------- #
# Per-corruption helpers (operate on tensors, return new tensors)             #
# --------------------------------------------------------------------------- #
def _apply_mask(batch: int, prob: float, device) -> torch.Tensor:
    """Per-sample Bernoulli mask [B] (bool) — which samples get the corruption."""
    return torch.rand(batch, device=device) < prob


def gps_noise(target_point: torch.Tensor, sigmas: Sequence[float],
              apply_mask: torch.Tensor) -> torch.Tensor:
    """Additive Gaussian localization noise on the GPS target_point.

    In this model target_point is [B, 2, 2] (two ego-frame waypoints — current and
    next — each an (x, y) in meters). A localization error is a single ego-pose
    offset, so the SAME (dx, dy) ~ N(0, σ²) is added to every waypoint of a sample.
    Rank-robust: also handles a plain [B, 2]. σ is sampled per sample from `sigmas`.
    """
    B = target_point.shape[0]
    dev, dt = target_point.device, target_point.dtype
    coords = target_point.shape[-1]                                          # xy = 2
    sig = torch.as_tensor(list(sigmas), device=dev, dtype=dt)
    sigma = sig[torch.randint(len(sigmas), (B,), device=dev)].unsqueeze(-1)  # [B,1]
    offset = torch.randn(B, coords, device=dev, dtype=dt) * sigma            # [B,2] one (dx,dy)/sample
    # broadcast the shared offset over any intervening waypoint dims, mask per sample
    off_view = (B,) + (1,) * (target_point.dim() - 2) + (coords,)            # e.g. [B,1,2]
    mask_view = (B,) + (1,) * (target_point.dim() - 1)                       # e.g. [B,1,1]
    offset = offset.view(off_view) * apply_mask.to(dt).view(mask_view)
    return target_point + offset


def speed_noise(vehicle_speed: torch.Tensor,
                speed_dists: Sequence[Tuple[float, float]],
                apply_mask: torch.Tensor) -> torch.Tensor:
    """Multiplicative ego-speed noise: speed *= clamp(N(mean,std), 0)."""
    B = vehicle_speed.shape[0]
    dev, dt = vehicle_speed.device, vehicle_speed.dtype
    means = torch.as_tensor([d[0] for d in speed_dists], device=dev, dtype=dt)
    stds = torch.as_tensor([d[1] for d in speed_dists], device=dev, dtype=dt)
    idx = torch.randint(len(speed_dists), (B,), device=dev)
    eta = (torch.randn(B, device=dev, dtype=dt) * stds[idx] + means[idx]).clamp_min(0.0)
    eta = torch.where(apply_mask, eta, torch.ones_like(eta))
    return vehicle_speed * eta.unsqueeze(-1)


def partial_occlusion(images: torch.Tensor, fracs: Sequence[float],
                      apply_mask: torch.Tensor) -> torch.Tensor:
    """Zero a random rectangle covering ~frac of the image area (last 2 dims).

    Works for camera_images [B,T,N,C,H,W] and delta_frames [B,T,3,S,S]; dtype is
    preserved (0 is valid for uint8 too).
    """
    out = images.clone()
    B, H, W = images.shape[0], images.shape[-2], images.shape[-1]
    for b in range(B):
        if not bool(apply_mask[b]):
            continue
        frac = float(fracs[int(torch.randint(len(fracs), (1,)).item())])
        rh = float(torch.empty(1).uniform_(0.4, 1.0).item())     # random aspect
        ph = min(H, max(1, int(round(rh * H))))
        pw = min(W, max(1, int(round((frac * H * W) / ph))))
        top = int(torch.randint(0, H - ph + 1, (1,)).item())
        left = int(torch.randint(0, W - pw + 1, (1,)).item())
        out[b, ..., top:top + ph, left:left + pw] = 0
    return out


def frame_freeze(delta_frames: torch.Tensor, apply_mask: torch.Tensor) -> torch.Tensor:
    """Burst frame drop: set the current delta frame to the previous one."""
    if delta_frames.shape[1] < 2:
        return delta_frames
    out = delta_frames.clone()
    m = apply_mask.view(-1, *([1] * (delta_frames.dim() - 2))).bool()  # [B,1,1,1]
    out[:, -1] = torch.where(m, delta_frames[:, -2], delta_frames[:, -1])
    return out


def lidar_jitter(lidar_bev: torch.Tensor, max_shift: int, drop_prob: float,
                 apply_mask: torch.Tensor) -> torch.Tensor:
    """Random integer spatial roll (localization shift) + random cell dropout."""
    out = lidar_bev.clone()
    for b in range(lidar_bev.shape[0]):
        if not bool(apply_mask[b]):
            continue
        sx = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        sy = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
        rolled = torch.roll(lidar_bev[b], shifts=(sx, sy), dims=(-2, -1))
        if drop_prob > 0:
            rolled = rolled * (torch.rand_like(rolled) > drop_prob).to(rolled.dtype)
        out[b] = rolled
    return out


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def apply_corruptions(
    di: DrivingInput,
    *,
    prob: float = 0.5,
    gps_sigmas: Sequence[float] = (5.0, 15.0),
    speed_dists: Sequence[Tuple[float, float]] = ((0.5, 0.2), (0.2, 0.2)),
    occlusion_fracs: Sequence[float] = (0.5, 0.8),
    framedrop_prob: float = 0.25,
    lidar_jitter_cfg: Optional[dict] = None,
) -> DrivingInput:
    """Return a corrupted copy of `di` (training augmentation)."""
    tp, sp, cam = di.target_point, di.vehicle_speed, di.camera_images
    bev, dframes = di.lidar_bev, di.delta_frames
    dev = tp.device
    B = tp.shape[0]

    if tp is not None:
        tp = gps_noise(tp, gps_sigmas, _apply_mask(B, prob, dev))
    if sp is not None:
        sp = speed_noise(sp, speed_dists, _apply_mask(B, prob, dev))
    if cam is not None:
        cam = partial_occlusion(cam, occlusion_fracs, _apply_mask(B, prob, dev))
    if dframes is not None:
        dframes = partial_occlusion(dframes, occlusion_fracs, _apply_mask(B, prob, dev))
        dframes = frame_freeze(dframes, _apply_mask(B, framedrop_prob, dev))
    if bev is not None and lidar_jitter_cfg:
        bev = lidar_jitter(
            bev,
            int(lidar_jitter_cfg.get("max_shift", 8)),
            float(lidar_jitter_cfg.get("drop_prob", 0.05)),
            _apply_mask(B, prob, dev),
        )

    return di._replace(target_point=tp, vehicle_speed=sp, camera_images=cam,
                       lidar_bev=bev, delta_frames=dframes)


# --------------------------------------------------------------------------- #
# Stateful EVAL-only constructs (closed-loop robustness eval in the agent)     #
# --------------------------------------------------------------------------- #
class LatencyBuffer:
    """FIFO control delay. `push(action)` returns the action issued
    `delay_steps` ago (holds the first action until the buffer fills).

    delay_steps = round(latency_ms / control_dt_ms), e.g. 200 ms @ 20 Hz -> 4.
    """

    def __init__(self, delay_steps: int):
        self.delay = max(0, int(delay_steps))
        self.buf: deque = deque()

    def reset(self):
        self.buf.clear()

    def push(self, action):
        self.buf.append(action)
        if len(self.buf) > self.delay + 1:
            self.buf.popleft()
        return self.buf[0]


class FrozenFrameHolder:
    """Burst frame drop: once `trigger`ed, `apply` returns the cached frozen
    frame for `drop_ticks` consecutive calls (camera-stream failure)."""

    def __init__(self, drop_ticks: int):
        self.drop_ticks = int(drop_ticks)
        self.frozen = None
        self.left = 0

    def trigger(self, frame):
        self.frozen = frame
        self.left = self.drop_ticks

    def apply(self, frame):
        if self.left > 0:
            self.left -= 1
            return self.frozen if self.frozen is not None else frame
        return frame
