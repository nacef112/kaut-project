from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union
import time

from hydra.core.config_store import ConfigStore

@dataclass
class VLMEncoderConfig:
    variant: str = 'OpenGVLab/InternVL2-1B'
    embed_dim: int = 512
    freeze: bool = False

    _target_: str = "simlingo_training.models.encoder.vlm.VLMEncoderModel"


@dataclass
class LanguageModelConfig:
    variant: str = 'OpenGVLab/InternVL2-1B'
    lora: bool = True
    lora_alpha: int = 64
    lora_r: int = 32
    lora_dropout: float = 0.1

    _target_: str = "simlingo_training.models.language_model.llm.LLM"


@dataclass
class DrivingModelConfig:
    vision_model: Any
    language_model: Any

    lr: float = 5e-2

    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.999)
    pct_start: float = 0.05
    speed_wps_mode: str = '2d'
    predict_route_as_wps: bool = True

    # Per-loss weights passed to summarise_losses.
    # language CE is much larger in magnitude, so downweight it relative to
    # the driving heads (route_loss, speed_wps_loss) which we keep at 1.0.
    loss_weights: Optional[Dict[str, float]] = field(
        default_factory=lambda: {
            "language_loss": 1.0,
            "route_loss": 1.0,
            "speed_wps_loss": 1.0,
        }
    )

    use_arc4rc_encoder: bool = False
    arc4rc_pretrained: str = "Luo-Yihang/4RC"
    arc4rc_num_frames: int = 5
    arc4rc_num_queries: int = 4

    use_internvit_moe: bool = False
    internvit_moe_layers: Optional[Any] = None   # None → defaults to [18..23] in vlm.py
    internvit_moe_num_experts: int = 3
    internvit_moe_aux_loss_weight: float = 0.01

    use_dinov2b_encoder: bool = False
    dinov2b_pretrained: str = "facebook/dinov2-base"
    dinov2b_num_frames: int = 10
    dinov2b_num_queries: int = 4
    dinov2b_unfreeze_last_n_layers: int = 3   # how many trailing DINOv2-B layers to unfreeze
    dinov2b_motion_head_layers: int = 2       # number of cross+self-attn+AdaLN blocks in MotionHead
    dinov2b_use_deformable: bool = True       # deformable sampling (True) vs full cross-attn (False)
    dinov2b_num_ref_points: int = 4           # K sampling points per source frame per query

    head_lr: float = 5e-5   # LR for route/speed query embeddings and prediction heads

    smoothness_loss_weight: float = 0.0   # 0 = disabled; set e.g. 0.1 to enable
    collision_loss_weight: float = 0.0    # 0 = disabled; set e.g. 0.1 to enable
    # Safety-margin loss (see models/rl/safety_margin.py). Penalises the TIMED trajectory for
    # passing within `margin_loss_distance` of where an agent WILL BE, using the oriented-box
    # geometry rft_verifier already validated. 0 = disabled.
    margin_loss_weight: float = 0.0
    margin_loss_distance: float = 2.0     # m; 23.5% of expert frames sit inside 2m (p25=3.34m)
    # RFT: multiply the trajectory losses by this on frames within `takeover_weight_band` of the
    # labelled failure point (phase.json::matched_redrive_frame). 1.0 = disabled.
    takeover_weight_near: float = 1.0
    takeover_weight_band: int = 10        # +-10 frames @ 4fps = +-2.5s around the failure
    # Tri-modal INDEPENDENT modality dropout (train only, 0.0 = no-op). Unlike
    # `fusion_dropout_prob`, which withholds BEV+forecast together, these are separate Bernoulli
    # draws, so a sample can get BEV-only / DeltaTok-only / both / NEITHER. The "neither" case is
    # what forces the target-point path to carry route information (the converged fusion model
    # was causally blind to the goal: 0/57 turn-flips).
    lidar_dropout_prob: float = 0.0
    delta_dropout_prob: float = 0.0
    # Same idea for the PREDICTIVE-fusion branches (BEV Stage-1 KV / forecast Stage-2 KV), which
    # `fusion_dropout_prob` otherwise withholds together. Independent draws, so "neither" can
    # happen -- the only case where the target point is the sole route signal.
    bev_dropout_prob: float = 0.0
    # Train ONLY the GPS/target-point encoder + LLM LoRA + the two fusion cross-attentions.
    # Freezes InternViT, the DeltaTok tokenizer, the FORECASTER (Predictor), the BEV encoder and
    # the driving heads -- so adaptation is forced into the target-point path rather than into
    # re-tuning perception. Overrides freeze_internvit when set.
    # Freeze the DeltaTok Predictor (43.1M). The tokenizer is always frozen; this additionally
    # pins the world-model head so a language-supervision stage cannot drift Stage-2's KV source.
    freeze_forecaster: bool = False

    tp_focus_freeze: bool = False
    speed_match_loss_weight: float = 0.0  # 0 = disabled; set e.g. 0.05 to enable
    speed_match_tau: float = 10.0         # distance decay constant (m) for speed match weight

    # DCT trajectory loss (VLANeXt-style frequency-domain prior on route/speed waypoints)
    dct_loss_weight: float = 0.0          # 0 = disabled; set e.g. 0.1 to enable
    dct_freq_split: float = 0.125         # fraction of DCT coeffs treated as low-frequency
    dct_low_freq_weight: float = 5.0      # weight on the low-frequency band (smooth shape)
    dct_high_freq_weight: float = 0.0     # weight on high frequencies (jitter) — VLANeXt drops these

    # LiDAR–camera BEV fusion branch (Transfuser/SeerDrive style). Produces K fused
    # tokens injected via the <MOTION_CONTEXT> slot, parallel to the independent InternViT.
    use_lidar_fusion: bool = False
    lidar_fusion_num_queries: int = 8     # K fused tokens -> num_motion_tokens
    lidar_fusion_in_channels: int = 1     # 1 (above-ground) or 2 (ground + above)
    lidar_fusion_layers: int = 2          # cross-attention fusion blocks
    lidar_fusion_image_pretrained: bool = True  # ImageNet init for the camera ResNet-34

    # Tri-modal fusion: LiDAR-BEV (Q-Former, K queries) + DeltaTok delta token (last
    # frame pair) -> K+1 motion tokens via <MOTION_CONTEXT>, parallel to InternViT.
    use_trimodal_fusion: bool = False
    fusion_num_queries: int = 8           # BEV scene queries; motion tokens = fusion_num_queries + 1
    fusion_layers: int = 2                # cross-attention blocks in the Q-Former
    fusion_in_channels: int = 1           # BEV channels (match lidar_bev_use_ground_plane)
    deltatok_ckpt: str = ""               # path to best_b2dheldout.ckpt (finetuned DeltaTok)
    deltatok_backbone: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"  # gated; override via DINOV3_BACKBONE env
    deltatok_frame_size: int = 512        # DeltaTok input frame size
    delta_frame_gap: int = 1              # frame gap for the eval agent's delta pair (≈0.25 s; matches dataset)

    # DeltaTok future world-model loss (DeepSight-style, lightweight): K world queries predict the
    # NEXT delta token (F_t -> F_{t+gap}), MSE-supervised against the frozen DeltaTok target.
    deltatok_world_loss_weight: float = 0.0   # 0 = disabled; set e.g. 0.2 to enable
    world_num_queries: int = 1                # future delta tokens to forecast (horizon = 1)

    # Predictive scene fusion (simlingo-pred "final proposal"): InternViT vision tokens are the
    # query of a two-stage cross-attention — Stage 1 grounds them in the LiDAR-BEV surround,
    # Stage 2 in a predicted near-future world state forecast by the DeltaTok Predictor.
    # Only BEV + DeltaTok branches are added; ViT/Qwen/GPS/language come straight from SimLingo.
    use_predictive_fusion: bool = False
    pred_stage1_layers: int = 2               # current-scene (vision x BEV) cross-attn blocks
    pred_stage2_layers: int = 2               # future-scene  (vision x predicted-future) blocks
    pred_predictor_layers: int = 6            # DeltaTok Predictor depth (trained from scratch)
    pred_predictor_heads: int = 12            # DeltaTok Predictor attention heads
    pred_world_loss_weight: float = 0.2       # aux MSE: forecast delta vs teacher-forced future delta
    # Modality (fusion) dropout: per-sample prob of withholding the fusion (BEV+forecast for
    # predictive, motion tokens for trimodal/lidar) during TRAINING, forcing the target-point/
    # command path to carry gradient. 0.0 = off (backward compatible). Eval always full fusion.
    fusion_dropout_prob: float = 0.0
    # DINOv3 -> InternViT gated residual fusion (single stage, no extra LLM tokens, no LiDAR).
    # InternViT tokens are the query; frozen DINOv3 patch tokens are key/value. alpha init 0 =>
    # identity at step 0. Requires data_module.base_dataset.load_delta_frames=True (raw [0,255]
    # frames — DINOv3 normalises internally, camera_images are already ImageNet-normalised).
    # Build the ORIGINAL SimLingo speed head (Sequential) instead of the fork's WaypointHead, so
    # upstream checkpoints (RenzKa epoch=013) load with zero missing keys. Required whenever
    # warm-starting from upstream weights — especially with frozen heads.
    legacy_speed_head: bool = False
    # Single-horizon DeltaTok FORECAST -> InternViT gated residual fusion (no LiDAR, no CoMo).
    # Frozen DeltaTok tokenizer + trainable Predictor forecast the next frame's features from PAST
    # z-tokens only; the K/V is the RESIDUAL (future - current) so the present is not re-injected.
    # Inverse-dynamics-guided future fusion into the ACTION QUERIES (IDOL-style). Replaces the
    # vision-token residual: the forecast is decoded into a MOTION feature (spatial map S + global g)
    # by an inverse-dynamics model, then cross-attended into the route/speed_wps query tokens — one
    # attention from the trajectory head instead of behind the whole LLM and a tanh(alpha) gate.
    # Horizon k is matched to the queries covering that time slice (transition k <-> waypoint k).
    use_idm_query_fusion: bool = False
    idm_num_horizons: int = 1                 # K forecast horizons; >1 enables per-waypoint alignment
    idm_dim: int = 256                        # inverse-dynamics feature width
    idm_heads: int = 8                        # query cross-attention heads
    idm_cl_iters: int = 0                     # closed-loop refinement iterations (0 = off)
    # Give the navigation goal a DIRECT one-attention path to the action queries (as key/value
    # alongside the predicted-motion map), instead of only the ~24-layer LLM self-attention route
    # that measured as causally dead (0/57 turn-flips; 0/58 for the plain baseline).
    idm_goal_kv: bool = True
    # Ego speed as its own conditioning branch (Fourier features). Today speed reaches the model only
    # as a rounded string in the prompt, yet the speed head regresses waypoint SPACING = speed.
    idm_speed_kv: bool = True
    # Warm-start the 43M Predictor from an already-trained one instead of random init (it is the
    # largest trainable block and the only one with no pretrained weights).
    idm_predictor_init_ckpt: str = ""
    # Drop the bottom fraction of motion keys (ego bonnet: cannot change, absorbed 28.6% of attention).
    idm_mask_bonnet_frac: float = 0.0
    use_delta_forecast_fusion: bool = False
    delta_forecast_ckpt: str = ""             # DeltaTok tokenizer ckpt (gxzdclsa best_b2dheldout)
    delta_fusion_dim: int = 512               # cross-attention width
    delta_fusion_heads: int = 8
    delta_predictor_layers: int = 6
    delta_predictor_heads: int = 12
    delta_kv_residual: bool = True            # feed (future - current), not the raw forecast
    delta_world_loss_weight: float = 0.2      # aux MSE: z_hat vs teacher-forced real future delta
    # Freeze SimLingo's InternViT (vision encoder) as well as DeltaTok.
    freeze_internvit: bool = False
    # Put the GOAL encoder (wp_encoder: <TARGET_POINT> -> embedding) in the high-LR head group.
    # It was falling back to the tiny base lr — 10x slower than the driving heads — even though it is
    # the module that must make the waypoint-form command legible. Measured: the goal is causally
    # ignored (mirroring it flips 0/57 turns). False reproduces the old behaviour.
    goal_encoder_head_lr: bool = True
    # Train the driving heads/queries so the waypoint path can exploit the fused features.
    train_driving_heads: bool = False
    use_dino_fusion: bool = False
    dino_fusion_only: bool = True             # freeze everything except the fusion adapter
    dino_fusion_dim: int = 512                # cross-attention width
    dino_fusion_heads: int = 8                # cross-attention heads
    dino_backbone: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dino_frame_size: int = 512                # DINOv3 input side -> N_d = (size/16)^2 KV tokens
    # Multi-horizon future Q-Former (decode-free): forecast K future latents, pool them with a
    # Q-Former (queries self-attend => horizons interact) before the Stage-2 vision cross-attn.
    pred_multi_horizon: bool = False
    pred_num_horizons: int = 4                # K future delta tokens (matches multi-horizon ckpt)
    pred_qformer_queries: int = 64            # M learnable Q-Former queries (future-summary tokens)
    pred_qformer_layers: int = 4              # Q-Former depth
    # Horizon spacing, in SAVED FRAMES (data is 4 fps -> 0.25 s per frame). None = uniform
    # 1-frame spacing, which measured as near-useless: ||z_target|| flat across t+1..t+4
    # (x0.96) and cumulative pairwise cos = +0.960. [2, 8] puts the horizons at 0.5 s / 2.0 s.
    pred_horizon_offsets: Optional[Any] = None
    # Emit [z_1, z_2 - z_1, ...] instead of cumulative deltas. Measured: cumulative cos
    # +0.960 vs incremental -0.162, i.e. this is what makes each horizon informative.
    pred_incremental_horizons: bool = False
    # Action-conditioned world model: >0 gives the forecaster a K-way decision embedding, so
    # it predicts "the scene GIVEN the ego does a" instead of an unconditional future. The
    # embedding is zero-initialised, so 0 and "trained-from-a-blind-checkpoint" are the same
    # model at step 0 -- fdrop03 (Driving Score 90) is preserved exactly.
    num_actions: int = 0

    # ------------------------------------------------------------------ #
    # Adversarial robustness fine-tune (AWP + corruption augmentation).    #
    # All default OFF -> existing training is unchanged unless enabled.    #
    # ------------------------------------------------------------------ #
    # Adversarial Weight Perturbation (Wu et al. 2020): perturb the input-facing
    # encoder/head weights in the loss-ascent direction each step, step there,
    # then restore. Flattens the weight-loss landscape for robust generalization.
    use_awp: bool = False
    awp_gamma: float = 0.01               # relative perturbation size: ||δ|| ∝ gamma·||w||
    awp_warmup_steps: int = 0             # delay AWP until the model has warmed up
    # which trainable weights AWP perturbs (substring match on qualified param name);
    # None / empty -> all trainable weight tensors. Default: gps/lidar encoders + heads.
    awp_modules: Optional[Tuple[str, ...]] = (
        "wp_encoder", "predictive_scene_encoder",
        "lidar_fusion_encoder", "trimodal_fusion_encoder", "adaptors.driving",
    )

    # Stochastic corruption augmentation (the robustness benchmark distribution).
    use_robust_aug: bool = False
    robust_aug_prob: float = 0.5          # per-sample prob each corruption is applied
    robust_gps_sigmas: Tuple[float, ...] = (5.0, 15.0)              # GPS noise σ (m)
    robust_speed_dists: Any = ((0.5, 0.2), (0.2, 0.2))  # speed η ~ N(mean,std); Any: OmegaConf rejects nested-tuple types
    robust_occlusion_fracs: Tuple[float, ...] = (0.5, 0.8)          # partial-observation area frac
    robust_framedrop_prob: float = 0.25   # prob of freezing the current delta frame
    robust_lidar_jitter: bool = True      # apply BEV roll + cell dropout
    robust_lidar_jitter_shift: int = 8    # max |roll| in BEV pixels
    robust_lidar_jitter_drop: float = 0.05  # BEV cell dropout prob

    # GRPO reinforcement fine-tuning block (only read by GRPODrivingModel).
    # group_size, kl_beta, lr, log_std_init, train_heads, w_collision/route/progress/speed/jerk
    rl: Optional[Any] = None

    _target_: str = "simlingo_training.models.driving.DrivingModel"


@dataclass
class DatasetBaseConfig:
    data_path: str = "/home/katrinrenz/coding/wayve_carla/database/expertv3_2*"
    bucket_path: str = "data/buckets"

    cut_bottom_quarter: bool = False
    use_1d_wps: bool = False

    use_commentary: bool = False
    use_qa: bool = False
    qa_augmentation: bool = True
    commentary_augmentation: bool = True
    use_old_towns: bool = False
    use_only_old_towns: bool = False
    use_town13: bool = False

    skip_first_n_frames: int = 10
    pred_len: int = 11 # including the current time step
    hist_len: int = 1 # including the current time step
    hist_len_commentary: int = 5 # including the current time step
    
    img_augmentation: bool = True
    img_augmentation_prob: float = 0.5
    img_shift_augmentation: bool = True
    img_shift_augmentation_prob: float = 0.5
    
    use_safety_flag: bool = False
    # Pin the dreamer safety flag to True instead of coin-flipping it (dataset_dreamer.py:53).
    # Under <INSTRUCTION_FOLLOWING> the target answer is the comply string regardless of
    # `safe_to_execute`, so half the samples carry a constant label -- useless for a
    # safe/unsafe reward. Only meaningful together with use_safety_flag=True.
    dreamer_force_safety: bool = False
    # Deterministic route-level holdout, hashed on the route directory name so the split is
    # identical across processes/ranks/runs. Dreamer has no val split of its own, so without
    # this any post-training safety number is measured on the training set.
    #   mode='train'   -> EXCLUDE the holdout routes (what a training run wants)
    #   mode='holdout' -> keep ONLY them (what the eval wants)
    route_holdout_frac: float = 0.0
    route_holdout_mode: str = 'train'

    num_route_points: int = 20

    route_as: str = 'target_point_command' # target_point_command, target_point, command
    use_lmdrive_commands: bool = True
    # 'center_square' (default, legacy): DINOv3 sees the middle 50% of the width (+-35.5 deg).
    # 'full_width': same horizontal extent as InternViT (+-55 deg), bottom band dropped, sizes
    # trimmed to multiples of 16 so nothing is resampled. Fixes the FOV mismatch but is OOD for the
    # frozen DeltaTok (trained on square 512x512) -- measure forecast quality before relying on it.
    delta_frame_crop: str = 'center_square'
    target_point_prob: Optional[float] = None  # if set (e.g. 0.6): P(target point) vs command in nav conditioning

    yield_commentary_fix: bool = True  # set False to revert yield/priority label override

    use_arc4rc_encoder: bool = False
    arc4rc_num_frames: int = 5
    arc4rc_num_queries: int = 4

    use_dinov2b_encoder: bool = False
    dinov2b_num_frames: int = 10
    dinov2b_num_queries: int = 4

    # Predictive scene fusion: enrich InternViT vision tokens in place (no <MOTION_CONTEXT>).
    # Mirrors model.use_predictive_fusion so the datamodule emits zero motion placeholders.
    use_predictive_fusion: bool = False

    load_agent_boxes: bool = False
    agent_box_max_dist: float = 30.0
    agent_box_max_count: int = 10

    # LiDAR BEV histogram (Transfuser/SeerDrive splat). Loaded per frame from lidar/NNNN.laz.
    load_lidar_bev: bool = False
    lidar_fusion_num_queries: int = 8      # must match model.lidar_fusion_num_queries (sets <MOTION_CONTEXT> count)
    lidar_bev_range: float = 32.0          # ± metres in x (forward) and y (lateral)
    lidar_bev_pixels_per_meter: float = 4.0  # 64 m * 4 = 256 px
    lidar_bev_hist_max: int = 5            # per-pixel count clip before normalize
    lidar_bev_split_height: float = 0.2    # ground (<=) vs above (>)
    lidar_bev_max_height: float = 100.0    # drop points above the vehicle
    lidar_bev_use_ground_plane: bool = False  # False -> 1 channel; True -> 2 channels (below, above)

    # DeltaTok delta frames: load the DeltaTok context window for the temporal token /
    # world-model forecaster. num_context_frames=2 -> single delta (F_{t-1}, F_t);
    # >2 -> a history [F_{t-(T-1)*gap}, ..., F_t] feeding the Predictor.
    load_delta_frames: bool = False
    num_context_frames: int = 2           # T frames ending at F_t (predictive fusion uses e.g. 4)
    fusion_num_queries: int = 8            # must match model.fusion_num_queries; motion tokens = +1
    delta_frame_gap: int = 1              # 1 saved frame ≈ 0.25 s ≈ DeltaTok's ~0.3 s delta (recon sweep: gap=1 best)
    delta_frame_size: int = 512          # square size DeltaTok / DINOv3 expects
    load_future_delta_frames: bool = False  # load the FUTURE pair (F_t, F_{t+gap}) for the world-model loss target

    # Recovery/takeover CoT (TakeVLA DAgger SFT). When True, frames under a route that has a
    # sibling cot_compact/ (or cot/) dir emit the coordinate-grounded recovery CoT: takeover
    # frames -> "{cot} Waypoints:" (action supervised); pretakeover -> language-only warning
    # (action_valid=False, waypoint loss masked). Base routes lack the dir and fall through.
    # VLM chain-of-thought annotations from vlm_cot_170k.pkl (dict keyed
    # "<route_basename>/<frame_id>" -> CoT text). Use the PKL, not the sibling .jsonl: the jsonl
    # stores absolute paths from the annotating machine and resolves 0% here.
    use_vlm_cot: bool = False
    vlm_cot_path: str = "data/vlm_cot_170k.pkl"  # set to your own CoT-annotation pkl; inert while use_vlm_cot=False
    # Train ONLY on frames that have a CoT annotation: the dataset index is filtered to the
    # pkl's keys, so every sample carries reasoning supervision instead of ~8% of them.
    vlm_cot_only: bool = False

    use_recovery_cot: bool = False
    recovery_cot_subdir: str = "cot_compact"  # 'cot_compact' (recommended for 1B) or 'cot' (verbose)

@dataclass
class DrivingDatasetConfig:
    # base: DatasetBaseConfig = field(default_factory=DatasetBaseConfig)
    _target_: str = "simlingo_training.dataloader.dataset_driving.Data_Driving"
    
@dataclass
class DreamerDatasetConfig:
    # base: DatasetBaseConfig = field(default_factory=DatasetBaseConfig)
    _target_: str = "simlingo_training.dataloader.dataset_dreamer.Data_Dreamer"
    
@dataclass
class QADatasetConfig:
    # base: DatasetBaseConfig = field(default_factory=DatasetBaseConfig)
    _target_: str = "simlingo_training.dataloader.dataset_eval_qa_comm.Data_Eval"
    
@dataclass
class InstEvalDatasetConfig:
    # base: DatasetBaseConfig = field(default_factory=DatasetBaseConfig)
    _target_: str = "simlingo_training.dataloader.dataset_eval_dreamer.Eval_Dreamer"

@dataclass
class DrivingDataModuleConfig:
    
    base_dataset: DatasetBaseConfig
    
    driving_dataset:Optional[ DrivingDatasetConfig] = field(default_factory=DrivingDatasetConfig)
    dreamer_dataset: Optional[DreamerDatasetConfig] = field(default_factory=DreamerDatasetConfig)
    qa_dataset: Optional[QADatasetConfig] = field(default_factory=QADatasetConfig)
    insteval_dataset: Optional[InstEvalDatasetConfig] = field(default_factory=InstEvalDatasetConfig)

    batch_size: int = 16
    num_workers: int = 10
    # Page-locked host memory is far scarcer than free RAM: at batch 16 with 4x512x512
    # context frames this is ~306 MB/batch x workers x ranks (~9.8 GB in flight), which
    # died as `CUDA error: invalid argument` in the pin-memory thread. False trades a
    # little H2D throughput for reliability.
    pin_memory: bool = True
    
    train_partitions: Optional[Dict[str, float]] = None
    train_partitions_dreamer: Optional[Dict[str, float]] = None
    use_global_img: bool = False

    _target_: str = "simlingo_training.dataloader.datamodule.DataModule"


@dataclass
class TrainConfig:
    model: DrivingModelConfig
    data_module: Any

    seed: int = 42
    gpus: int = 8

    resume: bool = False
    resume_path: Optional[str] = None

    debug: bool = False
    overfit: int = 0
    fp16_loss_scale: float = 32.0 # 0.0 means dynamic loss scaling, only used with deepspeed

    enable_wandb: bool = True
    wandb_project: Optional[str] = "simlingo"
    if debug:
        wandb_name: Optional[str] = f"debug"
        gpus: int = 1
    else:
        # wandb_name: Optional[str] = f"debug"
        name: Optional[str] = 'test'
        wandb_name: Optional[str] = f"{time.strftime('%Y_%m_%d_%H_%M_%S')}"
    
    # max_steps: int = 100_000
    max_epochs: int = 20
    precision: str = "bf16-mixed"
    strategy: str = "deepspeed_stage_2" # deepspeed_stage_2 ddp
    # val_check_interval: int = 5000
    val_every_n_epochs: int = 1

    # Trainer passthrough (smoke / debug). Defaults reproduce Lightning's behaviour:
    # limit_*_batches as int = number of batches, float in (0,1] = fraction. Typed Any
    # so an int on the CLI (e.g. limit_train_batches=4) stays an int, not 4.0.
    limit_train_batches: Any = 1.0
    limit_val_batches: Any = 1.0
    num_sanity_val_steps: int = 2
    max_steps: int = -1
    # Step-checkpoint interval. Was hardcoded to 25000 in train.py, which silently means
    # NO checkpoint at all for any short/step-capped run (the epoch checkpoint cannot fire
    # either, since such a run never completes an epoch). RL stages are step-capped, so
    # this must be settable. Default preserves the previous behaviour.
    ckpt_every_n_train_steps: int = 25000
    # Cap on retained STEP checkpoints. -1 (default) keeps every one, which is what filled the
    # disk and killed a run mid-write; short runs should set a small number.
    save_top_k_steps: int = -1
    # Lightning's default is 50. At ~20 s/step that is a 17-minute blind spot at the start
    # of a run, which is exactly when you need to see whether the reward signal exists.
    log_every_n_steps: int = 50

    checkpoint: Optional[str] = None


def register_configs():
    cs = ConfigStore.instance()
    cs.store(name="train_base", node=TrainConfig)
    cs.store(group="data_module", name="driving", node=DrivingDataModuleConfig)
    cs.store(group="data_module/base_dataset", name="dataset", node=DatasetBaseConfig)
    cs.store(group="model", name="driving", node=DrivingModelConfig)
    cs.store(group="model/vision_model", name="vlm", node=VLMEncoderConfig)
    cs.store(group="model/language_model", name="llm", node=LanguageModelConfig)


register_configs()
