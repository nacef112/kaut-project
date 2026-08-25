from typing import Dict, List, NamedTuple, Optional, Tuple, TypedDict
import torch
from torch import Tensor

class DatasetOutput(NamedTuple):
    conversation: Optional[list]
    answer: Optional[str]
    image_ff: Optional[Tensor]
    image_ff_org_size: Optional[Tensor]
    waypoints: Optional[List[Tuple[float, float]]]
    waypoints_1d: Optional[List[Tuple[float, float]]]
    path: Optional[str]
    target_points: Optional[List[Tuple[float, float]]]
    speed: Optional[float]
    placeholder_values: Optional[Dict]
    measurement_path: Optional[str]
    dataset: Optional[str]
    qa_templates: Optional[Tuple[str, str]] = None
    eval_infos: Optional[Dict] = None
    action_valid: Optional[bool] = True   # False => language-only (pre-takeover): waypoint loss masked
    rft_gt: Optional[dict] = None        # loaded rft/NNNN.json dict for FHR-GRPO verifier
    frame_id: Optional[str] = None       # stable per-frame id for SSR bookkeeping (= measurement_path)
    # Dreamer counterfactual metadata for the binary safety reward (GRPO). Keys:
    #   safe_to_execute (bool), activate_safety (bool), mode (str),
    #   org_wps [N,2] (the expert/original trajectory), new_wps [N,2] (the counterfactual one).
    # NOT `eval_infos`: datamodule.py sets that to None unless self.predict, which would make the
    # reward silently zero on the train path.
    dreamer_infos: Optional[dict] = None
    arc4rc_frames: Optional[Tensor] = None  # [T, 3, H, W] uint8, T consecutive frames
    agent_boxes: Optional[Tensor] = None   # [M, 6] (x, y, ext_x, ext_y, yaw, speed) ego-centric
    lidar_bev: Optional[Tensor] = None     # [C, 256, 256] float [0,1] BEV occupancy histogram
    delta_frames: Optional[Tensor] = None  # [2, 3, S, S] uint8 last frame pair (F_{t-1}, F_t) for DeltaTok
    future_delta_frames: Optional[Tensor] = None  # [2, 3, S, S] future pair (F_t, F_{t+gap}) — world-loss target

class LanguageLabel(NamedTuple):
    phrase_ids: Tensor  # [B, max(len(tokens))] int64
    phrase_valid: Tensor  # [B, max(len(tokens))] bool, valid, true => is fed into model
    phrase_mask: Tensor  # [B, max(len(tokens))] bool, mask, true => takes part in loss
    placeholder_values: list
    language_string: list
    loss_masking: Tensor

class DrivingOutput(NamedTuple):
    waypoints: Tensor  # [B, F, 2] float32
    # Auxiliary outputs (MUST be at the end):
    language_tokens: Tensor  # [B, max(len(tokens))]
    trajectory_tokens: Tensor  # [B, F, max(len(tokens))]

class TrainingOutput(NamedTuple):
    loss: Tensor  # [] floating
    loss_averages: Dict[str, Tensor]  # [] floating
    loss_values: Dict[str, Tensor]  # [B] floating
    loss_counts: Dict[str, Tensor]  # [B] int64

    driving_output: Optional[DrivingOutput] = None

class DrivingInput(NamedTuple):
    camera_images: torch.Tensor  # [B, T, N, C, H, W] uint8 [0, 255]  ff, fl ,fr, 2048 x 1280
    image_sizes: torch.Tensor
    camera_intrinsics: torch.Tensor  # [B, N, 3, 3] float32
    camera_extrinsics: torch.Tensor  # [B, N, 4, 4] float32
    vehicle_speed: torch.Tensor  # [B, S] float32 ms
    target_point: torch.Tensor  # [B, 2] float32
    prompt: LanguageLabel
    prompt_inference: LanguageLabel
    arc4rc_frames: Optional[torch.Tensor] = None  # [B, T, 3, H, W] float32 [0,255]
    agent_boxes: Optional[torch.Tensor] = None    # [B, M, 6] (x, y, ext_x, ext_y, yaw, speed) ego-centric
    lidar_bev: Optional[torch.Tensor] = None      # [B, C, 256, 256] float [0,1] BEV occupancy histogram
    delta_frames: Optional[torch.Tensor] = None   # [B, 2, 3, S, S] float last frame pair for DeltaTok
    future_delta_frames: Optional[torch.Tensor] = None  # [B, 2, 3, S, S] future pair (world-loss target)

class DrivingLabel(NamedTuple):
    waypoints: Tensor  # [B, F, 2] 11 future waypoints 0.2s apart
    path: Tensor
    answer: LanguageLabel
    image_ff_org: Tensor
    eval_infos: Optional[Dict] = None
    # [B] bool; True => waypoint/route regression supervised (default).
    # False => language-only (pre-takeover recovery): waypoint loss masked out.
    action_valid: Optional[Tensor] = None

class DrivingExample(NamedTuple):
    driving_input: DrivingInput
    driving_label: DrivingLabel
    run_id: List[str]
    qa_templates: Optional[Tuple[str, str]] = None
    rft_gt: Optional[List[dict]] = None    # one rft/NNNN.json dict per batch item (None for non-recovery)
    frame_id: Optional[List[str]] = None  # one stable frame id per batch item for SSR
    dreamer_infos: Optional[List[dict]] = None  # one dreamer counterfactual dict per batch item