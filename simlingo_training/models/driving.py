import datetime
import json
import os
import random
from pathlib import Path
from pprint import PrettyPrinter
from typing import Dict, Optional, Tuple, List

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from hydra.utils import get_original_cwd


from simlingo_training.models.adaptors.adaptors import DrivingAdaptor, LanguageAdaptor, WaypointInputAdaptor, AdaptorList
from simlingo_training.models.encoder.arc4rc_encoder import Arc4RCEncoder
from simlingo_training.models.robustness.awp import AWP, DEFAULT_AWP_MODULES
from simlingo_training.models.robustness.perturbations import apply_corruptions
import torch.nn.functional as F
from simlingo_training.models.utils import summarise_losses
from simlingo_training.utils.custom_types import (DrivingExample, DrivingInput,
                                                DrivingLabel, DrivingOutput,
                                                TrainingOutput)


pprint = PrettyPrinter().pprint

def decode_uint8(encoded: torch.Tensor) -> List[str]:
    return [row.tobytes().decode("utf-8").rstrip("\0") for row in encoded.cpu().numpy()]

class NormZeroOne(nn.Module):
    def __init__(self, min_max: Tuple[float, float]):
        super().__init__()
        self.register_buffer("min_max", torch.tensor(min_max, dtype=torch.float), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Normalise tensor to [0, 1] using values from min_max"""
        return (x - self.min_max[0]) / (self.min_max[1] - self.min_max[0])


class DrivingModel(pl.LightningModule):
    def __init__(
        self,
        cfg_data_module,
        processor,
        cache_dir,
        **cfg,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        for key, value in cfg.items():
            setattr(self, key, value)
            
        self.processor = processor
        
        self.prediction = {}
        
        self.predict_language = True
        
        self.cfg_data_module = cfg_data_module
        
        self.vision_model = hydra.utils.instantiate(
            self.vision_model,
            cfg_data_module=cfg_data_module,
            processor=self.processor,
            cache_dir=cache_dir,
            _recursive_=False
        )
            
        self.language_model = hydra.utils.instantiate(
            self.language_model,
            cache_dir=cache_dir,
            _recursive_=False
        )

        self.all_predictions = {}
        self.all_losses = {}
        
        driving = None
        # Inverse-dynamics-guided future fusion (IDOL-style): the forecast is injected into the ACTION
        # QUERIES, not the perception tokens. Built before the adaptor so the refiner can be attached.
        self.idm_forecast = None
        _query_refiner = None
        if getattr(self, 'use_idm_query_fusion', False):
            from simlingo_training.models.encoder.idm_forecast_fusion import (
                IDMForecastFusion, QueryMotionRefiner)
            self.idm_forecast = IDMForecastFusion(
                deltatok_ckpt=getattr(self, 'delta_forecast_ckpt', ''),
                backbone_name=getattr(self, 'deltatok_backbone', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
                predictor_layers=getattr(self, 'delta_predictor_layers', 6),
                predictor_heads=getattr(self, 'delta_predictor_heads', 12),
                num_horizons=getattr(self, 'idm_num_horizons', 1),
                idm_dim=getattr(self, 'idm_dim', 256),
                predictor_init_ckpt=getattr(self, 'idm_predictor_init_ckpt', ''),
                mask_bonnet_frac=getattr(self, 'idm_mask_bonnet_frac', 0.0),
            )
            _query_refiner = QueryMotionRefiner(
                q_dim=self.language_model.hidden_size,
                m_dim=getattr(self, 'idm_dim', 256),
                num_heads=getattr(self, 'idm_heads', 8),
                use_goal_kv=getattr(self, 'idm_goal_kv', True),
                use_speed_kv=getattr(self, 'idm_speed_kv', True),
            )

        driving = DrivingAdaptor(
            self.language_model.hidden_size,
            speed_wps_mode=self.speed_wps_mode,
            predict_route_as_wps=self.predict_route_as_wps,
            query_refiner=_query_refiner,
            world_num_queries=(
                getattr(self, 'world_num_queries', 1)
                if getattr(self, 'deltatok_world_loss_weight', 0.0) > 0.0 else 0
            ),
            legacy_speed_head=getattr(self, 'legacy_speed_head', False),
        )

        self.adaptors = AdaptorList(
            language=LanguageAdaptor(self.language_model),
            driving=driving,
        )

        self.wp_encoder = WaypointInputAdaptor(
            token_size=self.language_model.hidden_size,
            hidden_size=256,
            hidden_size2=512,
            norm_layer=NormZeroOne(min_max=(-50.0, 50.0)),
        )

        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor

        # 4RC frozen encoder (optional)
        self.arc4rc_encoder = None
        if getattr(self, 'use_arc4rc_encoder', False):
            self.arc4rc_encoder = Arc4RCEncoder(
                pretrained=self.arc4rc_pretrained,
                lm_hidden_size=self.language_model.hidden_size,
                num_frames=self.arc4rc_num_frames,
                num_queries=self.arc4rc_num_queries,
            )

        # DINOv2-Base temporal encoder (optional, lighter alternative to 4RC)
        self.dinov2b_encoder = None
        if getattr(self, 'use_dinov2b_encoder', False):
            from simlingo_training.models.encoder.dinov2b_encoder import DINOv2BEncoder
            self.dinov2b_encoder = DINOv2BEncoder(
                pretrained=getattr(self, 'dinov2b_pretrained', 'facebook/dinov2-base'),
                lm_hidden_size=self.language_model.hidden_size,
                num_frames=getattr(self, 'dinov2b_num_frames', 10),
                num_queries=getattr(self, 'dinov2b_num_queries', 4),
                unfreeze_last_n_layers=getattr(self, 'dinov2b_unfreeze_last_n_layers', 3),
                motion_head_layers=getattr(self, 'dinov2b_motion_head_layers', 2),
                num_ref_points=getattr(self, 'dinov2b_num_ref_points', 4),
                use_deformable_attention=getattr(self, 'dinov2b_use_deformable', True),
            )

        # LiDAR–camera BEV fusion branch (Transfuser/SeerDrive style). Produces K fused
        # tokens injected via <MOTION_CONTEXT>, in parallel to the independent InternViT.
        self.lidar_fusion_encoder = None
        if getattr(self, 'use_lidar_fusion', False):
            from simlingo_training.models.encoder.lidar_fusion_encoder import LidarCameraFusionEncoder
            self.lidar_fusion_encoder = LidarCameraFusionEncoder(
                lm_hidden_size=self.language_model.hidden_size,
                num_queries=getattr(self, 'lidar_fusion_num_queries', 8),
                lidar_in_channels=getattr(self, 'lidar_fusion_in_channels', 1),
                num_layers=getattr(self, 'lidar_fusion_layers', 2),
                image_pretrained=getattr(self, 'lidar_fusion_image_pretrained', True),
            )

        # Tri-modal fusion: frozen DeltaTok (last frame pair -> 1 token) + LiDAR-BEV
        # Q-Former -> (fusion_num_queries + 1) motion tokens via <MOTION_CONTEXT>.
        self.deltatok_encoder = None
        self.trimodal_fusion_encoder = None
        if getattr(self, 'use_trimodal_fusion', False):
            from simlingo_training.models.encoder.deltatok_encoder import DeltaTokEncoder
            from simlingo_training.models.encoder.trimodal_fusion_encoder import TriModalFusionEncoder
            self.deltatok_encoder = DeltaTokEncoder(
                ckpt_path=getattr(self, 'deltatok_ckpt', ''),
                backbone_name=getattr(self, 'deltatok_backbone', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
                frame_size=getattr(self, 'deltatok_frame_size', 512),
            )
            self.trimodal_fusion_encoder = TriModalFusionEncoder(
                lm_hidden_size=self.language_model.hidden_size,
                num_queries=getattr(self, 'fusion_num_queries', 8),
                lidar_in_channels=getattr(self, 'fusion_in_channels', 1),
                delta_dim=self.deltatok_encoder.DELTA_DIM,
                num_layers=getattr(self, 'fusion_layers', 2),
                # Independent per-modality dropout so a sample can see BEV-only, DeltaTok-only,
                # both, or NEITHER. The "neither" case is what forces the target-point path to
                # carry route information. 0.0 = exact no-op (backward compatible).
                lidar_dropout_prob=getattr(self, 'lidar_dropout_prob', 0.0),
                delta_dropout_prob=getattr(self, 'delta_dropout_prob', 0.0),
            )

        # Predictive scene fusion (simlingo-pred "final proposal"): the two added branches
        # (BEV + DeltaTok-Predictor) enrich the InternViT vision tokens IN PLACE via a
        # two-stage cross-attention (Stage 1: vision×BEV current-scene; Stage 2: vision×
        # predicted-future). No separate <MOTION_CONTEXT> tokens — the LLM consumes the
        # enriched vision tokens directly. ViT/Qwen/GPS/language are unchanged SimLingo.
        # Single-horizon DeltaTok FORECAST -> InternViT gated residual fusion (no LiDAR, no CoMo).
        # DeltaTok tokenizer stays frozen; only its Predictor + this adapter train.
        self.delta_forecast_fusion = None
        if getattr(self, 'use_delta_forecast_fusion', False):
            from simlingo_training.models.encoder.delta_forecast_fusion import DeltaForecastFusion
            self.delta_forecast_fusion = DeltaForecastFusion(
                lm_hidden_size=self.language_model.hidden_size,
                dim=getattr(self, 'delta_fusion_dim', 512),
                num_heads=getattr(self, 'delta_fusion_heads', 8),
                deltatok_ckpt=getattr(self, 'delta_forecast_ckpt', ''),
                backbone_name=getattr(self, 'deltatok_backbone', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
                predictor_layers=getattr(self, 'delta_predictor_layers', 6),
                predictor_heads=getattr(self, 'delta_predictor_heads', 12),
                kv_residual=getattr(self, 'delta_kv_residual', True),
            )

        # DINOv3 -> InternViT gated residual fusion (no LiDAR/BEV, no extra LLM tokens).
        # Identity at init (alpha=0), so a converged checkpoint is preserved at step 0.
        self.dino_intern_fusion = None
        if getattr(self, 'use_dino_fusion', False):
            from simlingo_training.models.encoder.dino_intern_fusion import DINOInternFusion
            self.dino_intern_fusion = DINOInternFusion(
                lm_hidden_size=self.language_model.hidden_size,
                dim=getattr(self, 'dino_fusion_dim', 512),
                num_heads=getattr(self, 'dino_fusion_heads', 8),
                backbone_name=getattr(self, 'dino_backbone', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
                frame_size=getattr(self, 'dino_frame_size', 512),
            )

        self.predictive_scene_encoder = None
        if getattr(self, 'use_predictive_fusion', False):
            from simlingo_training.models.encoder.predictive_fusion_encoder import PredictiveSceneEncoder
            self.predictive_scene_encoder = PredictiveSceneEncoder(
                lm_hidden_size=self.language_model.hidden_size,
                deltatok_ckpt=getattr(self, 'deltatok_ckpt', ''),
                deltatok_backbone=getattr(self, 'deltatok_backbone', 'facebook/dinov3-vitb16-pretrain-lvd1689m'),
                lidar_in_channels=getattr(self, 'fusion_in_channels', 1),
                stage1_layers=getattr(self, 'pred_stage1_layers', 2),
                stage2_layers=getattr(self, 'pred_stage2_layers', 2),
                predictor_num_hidden_layers=getattr(self, 'pred_predictor_layers', 6),
                predictor_num_heads=getattr(self, 'pred_predictor_heads', 12),
                multi_horizon=getattr(self, 'pred_multi_horizon', False),
                num_horizons=getattr(self, 'pred_num_horizons', 4),
                qformer_queries=getattr(self, 'pred_qformer_queries', 64),
                qformer_layers=getattr(self, 'pred_qformer_layers', 4),
                # >0 makes the world-model forecast decision-conditioned. Zero-init, so a
                # checkpoint trained without it (fdrop03, DS 90) behaves identically at load.
                num_actions=getattr(self, 'num_actions', 0),
                # Horizon spacing in SAVED FRAMES (4 fps -> 0.25 s each). Uniform 1-frame
                # spacing made the horizons 96% identical; [2,8] = 0.5 s and 2.0 s.
                horizon_offsets=getattr(self, 'pred_horizon_offsets', None),
                incremental_horizons=getattr(self, 'pred_incremental_horizons', False),
            )
        # transient cache: (z_hat, z_target) from the forecaster, consumed by forward_loss
        self._pred_aux = None

        # Adversarial Weight Perturbation (robustness fine-tune). AWP is a plain helper
        # (NOT an nn.Module) holding a back-reference to self, so it never enters
        # state_dict / .modules(). It reads named_parameters() lazily, so building it
        # here (after all submodules exist) is safe. Default OFF.
        self.awp = None
        if getattr(self, 'use_awp', False):
            self.awp = AWP(
                self,
                gamma=getattr(self, 'awp_gamma', 0.01),
                module_filter=getattr(self, 'awp_modules', DEFAULT_AWP_MODULES),
            )

        # --- TP-focus freeze: train ONLY the GPS encoder + LLM LoRA + the two cross-attentions ---
        # Everything that PRODUCES a modality is frozen; only the parts that COMBINE modalities and
        # read the goal are trainable. The point is to force adaptation into the target-point path
        # instead of letting the model re-tune its perception to compensate:
        #   trainable : wp_encoder (GPS/target point), LLM LoRA, stage1 + stage2 cross-attention
        #   frozen    : InternViT, DeltaTok tokenizer, the FORECASTER (Predictor), the BEV ResNet
        #               + bev/future projections, and the driving heads
        # Warm-starting from fdrop03 is what makes freezing the forecaster sensible -- its Predictor
        # is already fine-tuned, so there is nothing to gain by letting it drift.
        if getattr(self, 'tp_focus_freeze', False):
            _keep = ('wp_encoder', 'predictive_scene_encoder.stage1', 'predictive_scene_encoder.stage2')
            _tr, _fr = 0, 0
            for n, p in self.named_parameters():
                is_lora = 'lora' in n.lower()
                is_keep = any(n.startswith(k) or f'.{k}' in n for k in _keep)
                if is_lora or is_keep:
                    p.requires_grad = True
                    _tr += p.numel()
                else:
                    p.requires_grad = False
                    _fr += p.numel()
            print(f"[tp_focus_freeze] trainable {_tr/1e6:.2f}M | frozen {_fr/1e6:.1f}M "
                  f"(GPS encoder + LLM LoRA + stage1/stage2 cross-attn only)", flush=True)
            for _nm in ('vision_model', 'predictive_scene_encoder.forecaster', 'adaptors.driving'):
                _mod = self
                for _part in _nm.split('.'):
                    _mod = getattr(_mod, _part, None)
                    if _mod is None:
                        break
                if _mod is not None:
                    _n_tr = sum(q.numel() for q in _mod.parameters() if q.requires_grad)
                    print(f"    {_nm:<40s} trainable = {_n_tr/1e6:.3f}M", flush=True)

        # Freeze SimLingo's InternViT (vision encoder). DeltaTok + its DINOv3 are already frozen
        # inside DeltaForecaster. Trainable then: the Predictor, the fusion adapter, the LLM LoRA
        # and the driving heads — so the waypoint path CAN adapt to the fused features.
        # Freeze the DeltaTok PREDICTOR (the trainable world-model head). `forecaster.net` is the
        # DINOv3 tokenizer and is already frozen in the encoder's __init__; this targets
        # `forecaster.predictor` so the CoT stage is a gentle refinement of the LLM + fusion
        # adaptors + heads, and cannot drift the world model that Stage-2's KV depends on.
        if getattr(self, 'freeze_forecaster', False):
            _enc = getattr(self, 'predictive_scene_encoder', None)
            _fc = getattr(_enc, 'forecaster', None) if _enc is not None else None
            _pr = getattr(_fc, 'predictor', None) if _fc is not None else None
            assert _pr is not None, ("freeze_forecaster=True but predictive_scene_encoder."
                                     "forecaster.predictor was not found -- would be a silent no-op")
            _n = 0
            for _prm in _pr.parameters():
                _n += _prm.numel(); _prm.requires_grad_(False)
            print(f"[freeze] forecaster.predictor: froze {_n/1e6:.1f}M params", flush=True)

        if getattr(self, 'freeze_internvit', False) and not getattr(self, 'tp_focus_freeze', False):
            _n = 0
            for p in self.vision_model.parameters():
                if p.requires_grad:
                    _n += p.numel()
                p.requires_grad = False
            print(f"[freeze] InternViT frozen ({_n/1e6:.1f}M params)", flush=True)
            # The fusion adapter lives OUTSIDE vision_model, so it is unaffected. Re-assert that the
            # driving heads/queries stay trainable when requested (waypoint path must adapt).
            if getattr(self, 'train_driving_heads', False) and self.adaptors.driving is not None:
                _drv, _h = self.adaptors.driving, 0
                for _a in ['route_head', 'speed_wps_head', 'query_embeds_wps', 'query_embeds_speed']:
                    _m = getattr(_drv, _a, None)
                    if _m is None:
                        continue
                    _ps = [_m] if isinstance(_m, torch.Tensor) else list(_m.parameters())
                    for _p in _ps:
                        _p.requires_grad = True
                        _h += _p.numel()
                print(f"[freeze] driving heads TRAINABLE ({_h/1e6:.2f}M params)", flush=True)

        # Adapter-only training: freeze EVERYTHING except the DINOv3-fusion adapter, so the only
        # thing the driving/language losses can change is the residual visual correction. Gives a
        # clean attribution (any metric change is the adapter's doing) and cannot cause forgetting
        # in the converged SimLingo weights. Built last, after every submodule exists.
        if getattr(self, 'use_dino_fusion', False) and getattr(self, 'dino_fusion_only', True):
            _fusion_ids = {id(p) for p in self.dino_intern_fusion.parameters()} \
                if self.dino_intern_fusion is not None else set()
            _n_train = _n_frozen = 0
            for p in self.parameters():
                if id(p) in _fusion_ids:
                    _n_train += p.numel() if p.requires_grad else 0
                else:
                    if p.requires_grad:
                        _n_frozen += p.numel()
                    p.requires_grad = False
            # The frozen DINOv3 backbone lives inside the fusion module; keep it frozen.
            if self.dino_intern_fusion is not None:
                for p in self.dino_intern_fusion.dino.parameters():
                    p.requires_grad = False
            print(f"[dino_fusion] adapter-only training: trainable={_n_train/1e6:.2f}M, "
                  f"newly frozen={_n_frozen/1e6:.2f}M", flush=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.arc4rc_encoder is not None:
            self.arc4rc_encoder.backbone.eval()
            self.arc4rc_encoder.motion_decoder.eval()
        if self.dinov2b_encoder is not None:
            n_unfreeze = getattr(self, 'dinov2b_unfreeze_last_n_layers', 3)
            all_layers = self.dinov2b_encoder.backbone.encoder.layer
            n_freeze = len(all_layers) - n_unfreeze if n_unfreeze > 0 else len(all_layers)
            for layer in all_layers[:n_freeze]:
                layer.eval()
        return self

    def on_train_start(self):
        import time
        rank = self.global_rank
        if self.arc4rc_encoder is not None:
            t0 = time.time()
            device = next(self.arc4rc_encoder.parameters()).device
            T = self.arc4rc_encoder.num_frames
            dummy = torch.zeros(1, T, 3, 252, 448, dtype=torch.float32, device=device)
            with torch.no_grad():
                _ = self.arc4rc_encoder(dummy)
            torch.cuda.synchronize(device)
            print(f"[RANK {rank}] arc4rc warmup done in {time.time()-t0:.1f}s "
                  f"backbone.training={self.arc4rc_encoder.backbone.training}")
        if self.dinov2b_encoder is not None:
            t0 = time.time()
            device = next(self.dinov2b_encoder.parameters()).device
            T = getattr(self, 'dinov2b_num_frames', 10)
            dummy = torch.zeros(1, T, 3, 252, 448, dtype=torch.uint8, device=device)
            with torch.no_grad():
                _ = self.dinov2b_encoder(dummy)
            torch.cuda.synchronize(device)
            print(f"[RANK {rank}] dinov2b warmup done in {time.time()-t0:.1f}s")


    def on_train_batch_start(self, batch, batch_idx):
        if self.arc4rc_encoder is not None:
            self.arc4rc_encoder.backbone.eval()
            self.arc4rc_encoder.motion_decoder.eval()
        if self.dinov2b_encoder is not None:
            n_unfreeze = getattr(self, 'dinov2b_unfreeze_last_n_layers', 3)
            all_layers = self.dinov2b_encoder.backbone.encoder.layer
            n_freeze = len(all_layers) - n_unfreeze if n_unfreeze > 0 else len(all_layers)
            for layer in all_layers[:n_freeze]:
                layer.eval()


    def _ablate_modalities(self, scene_bev, scene_future):
        """EVAL-time single-modality ablation of the predictive fusion.

        WHY NOT JUST PASS lidar_bev=None: the fusion branch is gated on BOTH lidar_bev AND
        delta_frames being present (see forward/forward_model), so nulling either one skips the
        WHOLE predictive fusion -- a "no-LiDAR" arm and a "no-DeltaTok" arm would both silently
        collapse to the same unfused model and score identically.

        Instead we zero the fused token CONTENT of one branch, which is exactly what the
        train-time dropout does (bev_dropout_prob / delta_dropout_prob): token count and shapes
        stay identical, so nothing about the sequence layout changes between arms.

        READ THE RESULTS WITH THIS IN MIND: this lineage (fdrop03) trained with JOINT dropout
        (fusion_dropout_prob=0.3) and never per-modality dropout, so "BEV present, forecast zeroed"
        (and its mirror) is an input configuration the model never saw in training. These arms
        measure RELIANCE on a modality, not driving quality in a supported degraded mode.

        Set per process via EVAL_ABLATE_BEV=1 / EVAL_ABLATE_DELTA=1.
        """
        if not hasattr(self, '_abl_cfg'):
            import os as _os
            _on = lambda k: _os.environ.get(k, '').strip() not in ('', '0', 'false', 'False')
            self._abl_cfg = (_on('EVAL_ABLATE_BEV') or bool(getattr(self, 'ablate_bev', False)),
                             _on('EVAL_ABLATE_DELTA') or bool(getattr(self, 'ablate_delta', False)))
            self._abl_logged = False
        _ab, _ad = self._abl_cfg
        if not (_ab or _ad):
            return scene_bev, scene_future
        # Hard-fail rather than silently no-op: an ablation arm that quietly ran the full model
        # is indistinguishable from a real result in the leaderboard output.
        if _ab:
            assert scene_bev is not None, (
                "EVAL_ABLATE_BEV set but scene_bev is None -- the predictive fusion did not run "
                "(lidar_bev/delta_frames missing?), so this arm is NOT the intended ablation")
            scene_bev = torch.zeros_like(scene_bev)
        if _ad:
            assert scene_future is not None, (
                "EVAL_ABLATE_DELTA set but scene_future is None -- the predictive fusion did not "
                "run, so this arm is NOT the intended ablation")
            scene_future = torch.zeros_like(scene_future)
        if not self._abl_logged:
            print(f"[ablate] EVAL modality ablation ACTIVE  bev_zeroed={_ab}  delta_zeroed={_ad}"
                  + ("  (BOTH zeroed == fusion carries no scene information)" if (_ab and _ad) else ""),
                  flush=True)
            self._abl_logged = True
        return scene_bev, scene_future

    def forward(self,
        example: DrivingExample,
        return_language: Optional[bool] = None,
        prompt_ids: Optional[Tensor] = None,
    ) -> DrivingOutput:
        """
        Samples a trajectory from the model.
        """
        self.speed_wps, self.route, self.language = None, None, []
        try:
            driving_input = example.driving_input
        except AttributeError:
            driving_input = example
        
        if driving_input is not None:
            # Extract motion features for inference (same as training path)
            motion_features = None
            if self.arc4rc_encoder is not None and driving_input.arc4rc_frames is not None:
                with torch.no_grad():
                    motion_features = self.arc4rc_encoder(
                        driving_input.arc4rc_frames.to(next(self.arc4rc_encoder.parameters()).device)
                    )
            elif self.dinov2b_encoder is not None and driving_input.arc4rc_frames is not None:
                motion_features = self.dinov2b_encoder(
                    driving_input.arc4rc_frames.to(next(self.dinov2b_encoder.parameters()).device)
                )
            elif self.lidar_fusion_encoder is not None and driving_input.lidar_bev is not None:
                _dev = next(self.lidar_fusion_encoder.parameters()).device
                _cam = driving_input.camera_images[:, -1].to(_dev)         # [B, NP, C, H, W]
                _cur_cam = torch.cat([_cam[:, i] for i in range(_cam.shape[1])], dim=-1)
                motion_features = self.lidar_fusion_encoder(
                    driving_input.lidar_bev.to(_dev), _cur_cam
                )
            elif (self.trimodal_fusion_encoder is not None
                  and driving_input.lidar_bev is not None
                  and driving_input.delta_frames is not None):
                _dev = next(self.trimodal_fusion_encoder.parameters()).device
                delta_tok = self.deltatok_encoder(driving_input.delta_frames.to(_dev))
                motion_features = self.trimodal_fusion_encoder(
                    driving_input.lidar_bev.to(_dev), delta_tok
                )

            # Predictive scene fusion (inference): no future frame is needed — the Predictor
            # forecasts from the past context alone; vision tokens are enriched in place.
            scene_fusion = scene_bev = scene_future = None
            if (self.predictive_scene_encoder is not None
                    and driving_input.lidar_bev is not None
                    and driving_input.delta_frames is not None):
                _dev = next(self.predictive_scene_encoder.parameters()).device
                _frames = driving_input.delta_frames.to(_dev).float()
                scene_bev, scene_future, _, _ = self.predictive_scene_encoder.encode_context(
                    driving_input.lidar_bev.to(_dev), _frames, future_frame=None, return_aux=False,
                )
                scene_bev, scene_future = self._ablate_modalities(scene_bev, scene_future)
                scene_fusion = self.predictive_scene_encoder

            # Inference: same inverse-dynamics refinement, blind (no future frame anywhere).
            _m_S = _m_g = None
            if self.idm_forecast is not None and driving_input.delta_frames is not None:
                _idev = next(self.idm_forecast.parameters()).device
                _m_S, _m_g, _, _ = self.idm_forecast(
                    driving_input.delta_frames.to(_idev).float(),
                    future_frame=None, return_aux=False,
                )
            _g_tok = None
            if self.idm_forecast is not None and getattr(self, 'idm_goal_kv', True):
                _tp = driving_input.target_point
                if _tp is not None:
                    _wdev = next(self.wp_encoder.parameters()).device
                    _tp = _tp.to(_wdev).float()
                    if _tp.dim() == 2:
                        _tp = _tp.unsqueeze(1)
                    _g_tok = self.wp_encoder(_tp)
            _spd_i = None
            if self.idm_forecast is not None and getattr(self, 'idm_speed_kv', True):
                _sv = driving_input.vehicle_speed
                if _sv is not None:
                    _spd_i = _sv.reshape(_sv.shape[0], -1)[:, 0].float()
            adaptor_dict = self.adaptors(example, inference=True,
                                         motion_spatial=_m_S, motion_global=_m_g,
                                         goal_tokens=_g_tok, speed_scalar=_spd_i)
            _dino_tokens = None
            if self.dino_intern_fusion is not None and driving_input.delta_frames is not None:
                _ddev = next(self.dino_intern_fusion.parameters()).device
                _dino_tokens = self.dino_intern_fusion.encode_frame(
                    driving_input.delta_frames[:, -1].to(_ddev)
                )
            # Inference forecast: past frames ONLY (no future frame anywhere in this path).
            _delta_kv = None
            if self.delta_forecast_fusion is not None and driving_input.delta_frames is not None:
                _fdev = next(self.delta_forecast_fusion.parameters()).device
                _delta_kv, _, _ = self.delta_forecast_fusion.encode_kv(
                    driving_input.delta_frames.to(_fdev).float(),
                    future_frame=None, return_aux=False,
                )
            adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
                    adaptor_dict = adaptor_dict,
                    pixel_values = driving_input.camera_images,
                    placeholder_values = driving_input.prompt_inference.placeholder_values,
                    wp_encoder = self.wp_encoder,
                    motion_features = motion_features,
                    scene_fusion = scene_fusion,
                    scene_bev = scene_bev,
                    scene_future = scene_future,
                    dino_fusion = self.dino_intern_fusion,
                    dino_tokens = _dino_tokens,
                    delta_fusion = self.delta_forecast_fusion,
                    delta_kv = _delta_kv,
                )

            input_embeds_all = adaptor_dict["language_inputs"]
            attention_masks = adaptor_dict['language_inputs_mask']


        if self.predict_language:
            # per batch item because of padding
            for b_idx, (input_embed, attention_mask) in enumerate(zip(input_embeds_all, attention_masks)):
                input_embed = input_embed.unsqueeze(0)
                attention_mask = attention_mask.unsqueeze(0)
                if self.language_model.variant == 'OpenGVLab/InternVL2-4B':
                    eos = self.tokenizer.added_tokens_encoder['<|end|>']
                elif self.language_model.variant == 'OpenGVLab/InternVL2-2B':
                    eos = self.tokenizer.added_tokens_encoder['<|im_end|>']
                else:
                    eos = self.tokenizer.eos_token_id

                # BUG: input_embeds, cot
                sampled_tokens, input_embeds = self.language_model.greedy_sample(
                    input_embed,
                    eos_token_id=eos,
                    max_new_tokens=100,
                    input_embed_matrix=self.adaptors.language.embed_tokens.weight,
                    logit_matrix=self.adaptors.language.lm_head.weight,
                    attention_mask=attention_mask,
                    # position_ids=position_ids,
                )
                
                # CRITICAL: this second call builds the driving query tokens that ACTUALLY produce
                # the waypoints at inference. It must receive the same fusion conditioning as the
                # call at the top of this branch, otherwise the model trains WITH the inverse-
                # dynamics refinement and predicts WITHOUT it. Symptom when this was missing: the
                # paired ablation measured |traj change| = 0.0000 exactly (zeroing a refiner with
                # ||W|| = 1.61 changed nothing), because the refined queries were being computed,
                # used for the language stream, and then thrown away.
                inputs_driving = self.adaptors.driving(
                    driving_input,
                    motion_spatial=_m_S, motion_global=_m_g,
                    goal_tokens=_g_tok, speed_scalar=_spd_i,
                )
                input_embed_concat = torch.cat((input_embeds, inputs_driving["inputs"][b_idx].unsqueeze(0)), dim=1)
                features, logits = self.language_model.forward(input_embed_concat)

                len_driving = inputs_driving["inputs"].size(1)

                driving_features = features[:, -len_driving:]
                driving_logits = logits[:, -len_driving:]
                predictions = self.adaptors.driving.get_predictions(driving_features, driving_logits)
                    
                for k, v in predictions.items():
                    if v is not None:
                        if hasattr(self, k) and getattr(self, k) is not None:
                            if isinstance(v, torch.Tensor):
                                setattr(self, k, torch.cat((getattr(self, k), v), dim=0))
                            elif isinstance(v, list):
                                getattr(self, k).append(v)
                            else:
                                raise NotImplementedError(f"Type of {k} not supported")
                        else:
                            setattr(self, k, v)
                                
                self.language.append(self.tokenizer.batch_decode(sampled_tokens, skip_special_tokens=True)[0])
        else:
            # single forward pass same as during training so we can use the same function
            features = self.forward_model(driving_input, adaptor_dict)
            outputs_by_adaptor = self.adaptors.split_outputs_by_adaptor(adaptor_dict, features)
            predictions = self.adaptors.driving.get_predictions(outputs_by_adaptor['driving'])

            for k, v in predictions.items():
                if v is not None:
                    setattr(self, k, v)

        return self.speed_wps, self.route, self.language


    def forward_model(self, 
                      driving_input: DrivingInput, 
                      adaptor_dict: Dict, 
                      driving_labels: DrivingLabel = None,
                    #   language_embeds: Tensor = None
                      ) -> Tensor:
        """
        Forward model conditioned on the given driving input.
        """
        
        # Compute scene-motion tokens when a temporal encoder is active
        motion_features = None
        if self.arc4rc_encoder is not None and driving_input.arc4rc_frames is not None:
            motion_features = self.arc4rc_encoder(
                driving_input.arc4rc_frames.to(next(self.arc4rc_encoder.parameters()).device)
            )  # [B, T*num_queries, hidden_size]
        elif self.dinov2b_encoder is not None and driving_input.arc4rc_frames is not None:
            motion_features = self.dinov2b_encoder(
                driving_input.arc4rc_frames.to(next(self.dinov2b_encoder.parameters()).device)
            )  # [B, T*num_queries, hidden_size]
        elif self.lidar_fusion_encoder is not None and driving_input.lidar_bev is not None:
            # Fuse LiDAR BEV with the current front frame; the K fused tokens fill the
            # <MOTION_CONTEXT> slots. The InternViT branch is untouched / independent.
            _dev = next(self.lidar_fusion_encoder.parameters()).device
            # camera_images is [B, T, NP, C, H, W]; the front frame is split into NP
            # horizontal patches (1xNP) — stitch them back along width for the full frame.
            _cam = driving_input.camera_images[:, -1].to(_dev)         # [B, NP, C, H, W]
            _cur_cam = torch.cat([_cam[:, i] for i in range(_cam.shape[1])], dim=-1)  # [B, C, H, NP*W]
            motion_features = self.lidar_fusion_encoder(
                driving_input.lidar_bev.to(_dev), _cur_cam
            )  # [B, K, hidden_size]
        elif (self.trimodal_fusion_encoder is not None
              and driving_input.lidar_bev is not None
              and driving_input.delta_frames is not None):
            # Tri-modal: frozen DeltaTok (last frame pair) -> 1 delta token, fused with the
            # LiDAR-BEV Q-Former -> (K+1) motion tokens. InternViT stays independent.
            _dev = next(self.trimodal_fusion_encoder.parameters()).device
            delta_tok = self.deltatok_encoder(driving_input.delta_frames.to(_dev))  # [B,1,768], frozen
            motion_features = self.trimodal_fusion_encoder(
                driving_input.lidar_bev.to(_dev), delta_tok
            )  # [B, K+1, hidden_size]

        # Predictive scene fusion: encode the two added branches (BEV + forecast) ONCE here,
        # then enrich the InternViT vision tokens in place inside replace_placeholder_tokens.
        scene_fusion = scene_bev = scene_future = None
        self._pred_aux = None
        if (self.predictive_scene_encoder is not None
                and driving_input.lidar_bev is not None
                and driving_input.delta_frames is not None):
            _dev = next(self.predictive_scene_encoder.parameters()).device
            _frames = driving_input.delta_frames.to(_dev).float()       # [B,T,3,S,S] context
            _future = None
            if driving_input.future_delta_frames is not None:
                # future pair is [F_t, F_{t+gap}]; the forecaster only needs F_{t+gap}
                _future = driving_input.future_delta_frames[:, -1:].to(_dev).float()
            scene_bev, scene_future, _z_hat, _z_tgt = self.predictive_scene_encoder.encode_context(
                driving_input.lidar_bev.to(_dev), _frames, future_frame=_future,
                return_aux=self.training,
            )
            scene_bev, scene_future = self._ablate_modalities(scene_bev, scene_future)
            scene_fusion = self.predictive_scene_encoder
            self._pred_aux = (_z_hat, _z_tgt)

        # --- Modality (fusion) dropout ---------------------------------------------------
        # On a fraction of TRAINING samples, withhold the fusion signal — the BEV/forecast
        # enrichment (predictive) or the motion tokens (trimodal/lidar) — so the model cannot
        # answer from the fusion shortcut and the target-point/command path is FORCED to carry
        # the gradient. Measured motivation: the converged fusion model is causally blind to the
        # goal (0/57 turn-flips) because BEV+future made it redundant. Per-sample, TRAIN-ONLY;
        # eval always uses the full fusion. `fusion_dropout_prob=0` (default) => no-op / backward
        # compatible. (The DeltaTok world-model aux loss is left on all samples so the forecaster
        # keeps training regardless of dropout.)
        fusion_keep_mask = None
        _fdrop = getattr(self, 'fusion_dropout_prob', 0.0)
        if self.training and _fdrop > 0.0 and (motion_features is not None or scene_fusion is not None):
            _bs = driving_input.camera_images.size(0)
            _mdev = motion_features.device if motion_features is not None else scene_bev.device
            fusion_keep_mask = (torch.rand(_bs, device=_mdev) >= _fdrop).float()  # [B] 1=keep, 0=drop
            if motion_features is not None:
                motion_features = motion_features * fusion_keep_mask.view(_bs, *([1] * (motion_features.dim() - 1)))

        # INDEPENDENT per-modality dropout for the predictive-fusion branches. `fusion_dropout_prob`
        # above withholds BEV+forecast TOGETHER, so a sample either has the full fusion or none of
        # it. These are separate Bernoulli draws, so a sample can get BEV-only, forecast-only, both,
        # or NEITHER -- and "neither" is the only configuration in which the target point is the
        # sole route signal, which is what actually forces the TP path to carry weight. At p=0.2
        # each: 64% both, 32% one, 4% neither.
        # Zeroing the token CONTENT (not masking keys out of the softmax) keeps the token count
        # identical between train and eval, so no train/eval shape divergence. TRAIN-ONLY; p=0 is
        # an exact no-op, so existing checkpoints are unaffected.
        _bdrop = getattr(self, 'bev_dropout_prob', 0.0)
        _ddrop = getattr(self, 'delta_dropout_prob', 0.0)
        if self.training and (_bdrop > 0.0 or _ddrop > 0.0) and scene_fusion is not None:
            _bs2 = driving_input.camera_images.size(0)
            if scene_bev is not None and _bdrop > 0.0:
                _kb = (torch.rand(_bs2, device=scene_bev.device) >= _bdrop).float()
                scene_bev = scene_bev * _kb.view(_bs2, *([1] * (scene_bev.dim() - 1)))
                self._last_bev_keep = float(_kb.mean())
            if scene_future is not None and _ddrop > 0.0:
                _kd = (torch.rand(_bs2, device=scene_future.device) >= _ddrop).float()
                scene_future = scene_future * _kd.view(_bs2, *([1] * (scene_future.dim() - 1)))
                self._last_delta_keep = float(_kd.mean())

        # DINOv3 tokens for the residual vision correction. NOTE: we must feed RAW [0,255] pixels —
        # `camera_images` are already ImageNet-normalised and would be double-normalised by DINOv3's
        # processor. `delta_frames[:, -1]` is the current frame F_t, raw uint8, 512x512 square crop.
        dino_tokens = None
        if self.dino_intern_fusion is not None and driving_input.delta_frames is not None:
            _ddev = next(self.dino_intern_fusion.parameters()).device
            dino_tokens = self.dino_intern_fusion.encode_frame(
                driving_input.delta_frames[:, -1].to(_ddev)
            )

        # DeltaTok single-horizon forecast: predict the NEXT frame's features from the past frames
        # (blind — the Predictor rolls forward from past z-tokens). The real future frame is used
        # ONLY as the aux world-model target during training; it never conditions the forecast.
        delta_kv = None
        self._delta_aux = None
        if self.delta_forecast_fusion is not None and driving_input.delta_frames is not None:
            _fdev = next(self.delta_forecast_fusion.parameters()).device
            _fut = None
            if self.training and driving_input.future_delta_frames is not None:
                # future pair is [F_t, F_{t+gap}] -> the forecaster wants F_{t+gap}
                _fut = driving_input.future_delta_frames[:, -1:].to(_fdev).float()
            delta_kv, _z_hat, _z_tgt = self.delta_forecast_fusion.encode_kv(
                driving_input.delta_frames.to(_fdev).float(),
                future_frame=_fut,
                return_aux=self.training,
            )
            self._delta_aux = (_z_hat, _z_tgt)

        adaptor_dict = self.vision_model.image_encoder.replace_placeholder_tokens(
            adaptor_dict = adaptor_dict,
            pixel_values = driving_input.camera_images,
            placeholder_values = driving_input.prompt.placeholder_values,
            wp_encoder = self.wp_encoder,
            motion_features = motion_features,
            scene_fusion = scene_fusion,
            scene_bev = scene_bev,
            scene_future = scene_future,
            fusion_keep_mask = fusion_keep_mask,
            dino_fusion = self.dino_intern_fusion,
            dino_tokens = dino_tokens,
            delta_fusion = self.delta_forecast_fusion,
            delta_kv = delta_kv,
        )

        position_ids = None
        adaptor_embeds = adaptor_dict["inputs"]
        adaptor_mask = adaptor_dict['inputs_mask']

        input_embeds = adaptor_embeds
        input_embeds = input_embeds.to(
            dtype=self.language_model.model.dtype
        )
        attention_mask = adaptor_mask

        outputs = self.language_model.model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=input_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        features = outputs.hidden_states[-1]
        logits = outputs[0]

        vision_features, adaptor_features = features.split(
            [features.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        vision_logits, adaptor_logits = logits.split(
            [logits.size(1) - adaptor_embeds.size(1), adaptor_embeds.size(1)], dim=1
        )
        return adaptor_features, adaptor_logits
    

    def forward_loss(self, example: DrivingExample, per_sample=False) -> TrainingOutput:
        """
        Forward pass of the model for a driving input, followed by
        computing the next token cross-entropy loss.

        Args:
            driving_input: input to the vision encoder.
            text_ids: Text ids tensor of shape [B, T]. These are input to the model and used in the loss.
            text_mask: Text mask tensor of shape [B, T].
        """

        # Inverse-dynamics future signal for the ACTION queries. Blind forecast (past frames only);
        # the real future frame is used ONLY as the aux world-model target, never as a conditioner.
        _motion_S = _motion_g = None
        self._idm_aux = None
        if self.idm_forecast is not None and example.driving_input.delta_frames is not None:
            _idev = next(self.idm_forecast.parameters()).device
            _fut = None
            if self.training and example.driving_input.future_delta_frames is not None:
                _fut = example.driving_input.future_delta_frames[:, -1:].to(_idev).float()
            _motion_S, _motion_g, _zh, _zt = self.idm_forecast(
                example.driving_input.delta_frames.to(_idev).float(),
                future_frame=_fut, return_aux=self.training,
            )
            self._idm_aux = (_zh, _zt)

        # GOAL AS KEY/VALUE for the action queries: the same wp_encoder embedding the LLM receives,
        # but given a ONE-ATTENTION path to the trajectory heads instead of ~24 LLM layers. Measured
        # motivation: the goal is provably fed to the LLM yet mirroring it flips 0/57 turns (0/58 for
        # the plain baseline) -- a shared defect, i.e. the routing, not the fusion.
        _goal_tok = None
        if self.idm_forecast is not None and getattr(self, 'idm_goal_kv', True):
            _tp = example.driving_input.target_point
            if _tp is not None:
                _wdev = next(self.wp_encoder.parameters()).device
                _tp = _tp.to(_wdev).float()
                if _tp.dim() == 2:
                    _tp = _tp.unsqueeze(1)                      # [B,2] -> [B,1,2]
                _goal_tok = self.wp_encoder(_tp)                # [B, n_g, lm_hidden]

        _spd = None
        if self.idm_forecast is not None and getattr(self, 'idm_speed_kv', True):
            _sv = example.driving_input.vehicle_speed
            if _sv is not None:
                _spd = _sv.reshape(_sv.shape[0], -1)[:, 0].float()
        adaptor_dict = self.adaptors(example, motion_spatial=_motion_S, motion_global=_motion_g,
                                     goal_tokens=_goal_tok, speed_scalar=_spd)
        adaptor_embeds = adaptor_dict["inputs"]
        adaptor_mask = adaptor_dict['inputs_mask']

        adaptor_features, adaptor_logits = self.forward_model(example.driving_input, adaptor_dict, driving_labels=example.driving_label)
        loss_dict = self.adaptors.compute_loss(adaptor_features, adaptor_logits, adaptor_dict, example)

        loss_dict_only_losses = {k:v for k, v in loss_dict.items() if k.endswith("loss")}
        loss_logs = {k:v for k, v in loss_dict.items() if k.endswith("log")}

        # --- RFT: train harder on the frames where the old policy actually FAILED ---
        # The redrive data labels this: every window's phase.json carries
        # `matched_redrive_frame`, the frame of expert behaviour corresponding to the deployed
        # policy's failure point (1122/1122 windows, match_dist p50 = 0.23 m). Frames near it
        # are the decisive ones. This is the honest simple form of rejection fine-tuning:
        # emphasise demonstrated failures rather than sample K candidates and keep the best --
        # best-of-K under our verifier reduces to "move toward the expert", which the SFT
        # smooth_l1 already does with a gradient instead of a sampled search.
        # Weight, do not filter: filtering to the +-10-frame band would drop ~72% of the data
        # and risk regressing a converged checkpoint. Off unless takeover_weight_near > 1.
        _tw = getattr(self, 'takeover_weight_near', 1.0) if self.training else 1.0
        if _tw > 1.0:
            _fids = getattr(example, 'frame_id', None)
            if _fids is not None:
                from simlingo_training.models.rl.takeover_weight import takeover_weights
                _w = takeover_weights(
                    _fids, near=int(getattr(self, 'takeover_weight_band', 10)), w_near=_tw)
                for _k in ('speed_wps_loss', 'route_loss'):
                    if _k in loss_dict_only_losses:
                        _v, _c = loss_dict_only_losses[_k]
                        if _v.shape[0] == len(_w):
                            # These losses are [B, N] (per waypoint), NOT [B]: a bare [B] weight
                            # broadcasts against the WAYPOINT axis and raises
                            # "size of tensor a (10) must match tensor b (5)". Reshape to
                            # [B,1,1,...] so it scales per SAMPLE -- same idiom as the fusion
                            # dropout mask above (driving.py:~622).
                            _wt = torch.tensor(_w, device=_v.device, dtype=_v.dtype)
                            loss_dict_only_losses[_k] = (
                                _v * _wt.view(-1, *([1] * (_v.dim() - 1))), _c)

        pred_labels = {k:v for k, v in loss_dict.items() if not k.endswith("loss") and not k.endswith("log")}

        # --- Auxiliary losses (training only — keep val/loss comparable to pretrained baseline) ---
        # --- Smoothness loss: penalise acceleration (2nd-order finite difference) ---
        _smooth_w = getattr(self, 'smoothness_loss_weight', 0.0) if self.training else 0.0
        if _smooth_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            _smooth = torch.zeros(B, device=adaptor_features.device)
            for _key in ('route_prediction', 'speed_wps_prediction'):
                _wps = pred_labels.get(_key)
                if _wps is not None and _wps.shape[1] >= 3:
                    _a = _wps[:, 2:] - 2 * _wps[:, 1:-1] + _wps[:, :-2]  # [B, N-2, 2]
                    _smooth = _smooth + (_a ** 2).sum(-1).mean(1)          # [B]
            loss_dict_only_losses['smoothness_loss'] = (
                _smooth_w * _smooth,
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )

        # --- DCT trajectory loss (VLANeXt-style frequency-domain prior on forecasted waypoints) ---
        # DCT-II the predicted route/speed waypoint sequences along the time axis and match the
        # GT in frequency space, emphasising LOW frequencies (the smooth dominant trajectory shape)
        # and dropping high-frequency jitter. Always emit the key when enabled (DDP-safe).
        _dct_w = getattr(self, 'dct_loss_weight', 0.0) if self.training else 0.0
        if _dct_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            _dct = torch.zeros(B, device=adaptor_features.device)
            for _pk, _lk in (('route_prediction', 'route_label'),
                             ('speed_wps_prediction', 'speed_wps_label')):
                _pred = pred_labels.get(_pk)
                _tgt = pred_labels.get(_lk)
                if (_pred is not None and _tgt is not None
                        and _pred.shape[1] >= 2 and _pred.shape == _tgt.shape):
                    _dct = _dct + self._dct_trajectory_loss(_pred, _tgt)   # [B]
            loss_dict_only_losses['dct_loss'] = (
                _dct_w * _dct,
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )

        # --- Collision avoidance loss (softplus signed-distance, temporal decay, class weight) ---
        _coll_w = getattr(self, 'collision_loss_weight', 0.0) if self.training else 0.0
        _agent_boxes = example.driving_input.agent_boxes
        _route_pred = pred_labels.get('route_prediction')
        # NOTE: the key must be added on EVERY rank whenever the loss is enabled, even when
        # this batch lacks agent boxes / route predictions (e.g. dreamer batches). Otherwise
        # ranks log a different set of metrics and log_training_output's sync_dist=True
        # collectives mismatch across ranks → DDP deadlock (NCCL watchdog). Fall back to a
        # zero loss when the data is unavailable.
        if _coll_w > 0.0 and _agent_boxes is not None and _route_pred is not None:
            B, N, _ = _route_pred.shape
            _ab = _agent_boxes.to(_route_pred.device)           # [B, M, 6] (x,y,ex,ey,yaw,speed)

            # Valid mask — zero-padded rows have zero extent
            _valid = (_ab[:, :, 2:4].norm(dim=-1) > 0).float() # [B, M]

            _alpha = torch.ones(B, _ab.shape[1], device=_route_pred.device)  # [B, M]

            # Temporal decay: γ=0.9 → near-future steps penalised more
            _gamma = (0.9 ** torch.arange(N, device=_route_pred.device)).float()  # [N]

            # Ego half-diagonal (fixed vehicle size: 4.5m × 2m)
            _r_ego = (4.5**2 + 2.0**2) ** 0.5 / 2            # ≈ 2.44m

            # Agent half-diagonals from extents
            _r_agents = _ab[:, :, 2:4].norm(dim=-1) / 2       # [B, M]

            # Signed separation: positive=apart, negative=overlapping
            _c_ego = _route_pred.unsqueeze(2)                  # [B, N, 1, 2]
            _c_agents = _ab[:, None, :, :2]                    # [B, 1, M, 2]
            _centre_dist = (_c_ego - _c_agents).norm(dim=-1)   # [B, N, M]
            _sep = _centre_dist - (_r_ego + _r_agents[:, None, :])  # [B, N, M]

            # Safety margin m=1.0m; softplus(-sep + m) ≈ relu(m - sep) but smooth
            _m = 1.0
            _penalty = F.softplus(_m - _sep)                   # [B, N, M]

            # Apply masks and weights, then reduce
            _penalty = _penalty * _valid[:, None, :] * _alpha[:, None, :]  # zero padded
            _penalty = (_penalty * _gamma[None, :, None]).sum(dim=(1, 2))  # [B]

            loss_dict_only_losses['collision_loss'] = (
                _coll_w * _penalty,
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )
        elif _coll_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            loss_dict_only_losses['collision_loss'] = (
                torch.zeros(B, device=adaptor_features.device),
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )

        # --- Safety-margin loss: back off BEFORE committing to a plan that would hit ---
        # Differs from `collision_loss` above in three ways, each measured rather than assumed:
        #  1. MOVING agents. The block above uses agent_boxes at t=0, i.e. treats every agent as
        #     parked; a vehicle driving toward the ego looks safe. This uses rft `agents[*].future`.
        #  2. ORIENTED boxes, not half-diagonal circles. rft_verifier.py records what circles
        #     cost: "flagged 22% of real, non-crashing GT frames as colliding".
        #  3. The TIMED trajectory (speed_wps), not the geometric path (route). Whether you hit
        #     a moving agent depends on when you arrive, and rft_verifier scores speed_wps too --
        #     so the training signal and the eval reward now measure the same thing.
        # Margin, not collision: the expert collides on 0.0% of frames and the current policy on
        # 0/80, so a collision indicator has no gradient. Clearance does (23.5% inside 2m).
        _marg_w = getattr(self, 'margin_loss_weight', 0.0) if self.training else 0.0
        _rft = getattr(example, 'rft_gt', None)
        _speed_pred = pred_labels.get('speed_wps_prediction')
        # Same DDP contract as collision_loss above: emit the key on EVERY rank whenever the
        # loss is enabled, else sync_dist=True collectives mismatch and NCCL deadlocks.
        if _marg_w > 0.0 and _rft is not None and _speed_pred is not None \
                and any(g is not None for g in _rft):
            from simlingo_training.models.rl.safety_margin import margin_loss as _margin_loss
            _pen = _margin_loss(
                _speed_pred[..., :2].float(), _rft,
                margin=getattr(self, 'margin_loss_distance', 2.0),
            )
            loss_dict_only_losses['margin_loss'] = (
                _marg_w * _pen,
                torch.ones(_pen.shape[0], dtype=torch.long, device=adaptor_features.device),
            )
        elif _marg_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            loss_dict_only_losses['margin_loss'] = (
                torch.zeros(B, device=adaptor_features.device),
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )

        # --- Speed matching loss: ego should not be faster than close lead vehicle ---
        # v_e(t) = ||P_t - P_{t-1}|| / 0.2  (from route deltas)
        # Lead vehicle = closest agent in front (x > 0, |y| < 2m, valid)
        # L = Σ_t  exp(-d_lead/τ)  ×  max(0, v_e(t) - v_lead)²
        _speed_w = getattr(self, 'speed_match_loss_weight', 0.0) if self.training else 0.0
        if _speed_w > 0.0 and _agent_boxes is not None and _route_pred is not None:
            B = _route_pred.shape[0]
            _ab = _agent_boxes.to(_route_pred.device)          # [B, M, 6]
            _valid = (_ab[:, :, 2:4].norm(dim=-1) > 0).float() # [B, M]

            # Identify lead vehicle: in front (x > 0) and approximately same lane (|y| < 2m)
            _ax, _ay = _ab[:, :, 0], _ab[:, :, 1]
            _lead_mask = (_ax > 0) & (_ay.abs() < 2.0) & (_valid > 0)  # [B, M]

            # Distance to each candidate agent
            _d_agents = (_ax ** 2 + _ay ** 2).sqrt()           # [B, M]
            _d_agents_masked = _d_agents.masked_fill(~_lead_mask, 1e6)

            # Pick closest lead vehicle per sample
            _d_lead, _lead_idx = _d_agents_masked.min(dim=1)   # [B]
            _v_lead = _ab[torch.arange(B), _lead_idx, 5]       # [B] agent speed (m/s)
            _has_lead = _lead_mask.any(dim=1).float()           # [B] 0 if no lead vehicle

            # Ego speed from consecutive route waypoints: v(t) = ||P_t - P_{t-1}|| / 0.2
            _dt = 0.2
            _v_ego = (_route_pred[:, 1:] - _route_pred[:, :-1]).norm(dim=-1) / _dt  # [B, N-1]

            # Temporal weighting: exp(-d_lead / τ), τ from config
            _tau = getattr(self, 'speed_match_tau', 10.0)
            _w_t = torch.exp(-_d_lead / _tau)                  # [B]

            # Asymmetric penalty: only when ego is faster than lead
            _excess = F.relu(_v_ego - _v_lead[:, None]) ** 2   # [B, N-1]
            _speed_loss = (_w_t * _has_lead)[:, None] * _excess
            _speed_loss = _speed_loss.mean(1)                   # [B]

            loss_dict_only_losses['speed_match_loss'] = (
                _speed_w * _speed_loss,
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )
        elif _speed_w > 0.0:
            # Always emit the key (zero loss) so every rank logs the same metric set — see
            # the collision_loss note above on the sync_dist DDP-deadlock hazard.
            B = example.driving_input.camera_images.shape[0]
            loss_dict_only_losses['speed_match_loss'] = (
                torch.zeros(B, device=adaptor_features.device),
                torch.ones(B, dtype=torch.long, device=adaptor_features.device),
            )

        # --- DeltaTok world-model loss (DeepSight-style future prediction, lightweight) ---
        # World queries predict the NEXT delta token; supervised (MSE) against the frozen
        # finetuned DeltaTok on the real future pair (F_t, F_{t+gap}). Always emit the key when
        # enabled (zero fallback) for DDP sync safety.
        _world_w = getattr(self, 'deltatok_world_loss_weight', 0.0) if self.training else 0.0
        if _world_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            _world_pred = pred_labels.get('world_prediction')          # [B, K, 768]
            _fut = example.driving_input.future_delta_frames
            if (_world_pred is not None and _fut is not None
                    and self.deltatok_encoder is not None):
                with torch.no_grad():
                    _world_tgt = self.deltatok_encoder(
                        _fut.to(next(self.deltatok_encoder.parameters()).device)
                    ).detach()                                         # [B, 1, 768] frozen target
                _world_pred = _world_pred.to(_world_tgt.dtype)
                _world_loss = F.mse_loss(_world_pred, _world_tgt, reduction='none').mean(dim=(1, 2))  # [B]
                loss_dict_only_losses['deltatok_world_loss'] = (
                    _world_w * _world_loss,
                    torch.ones(B, dtype=torch.long, device=adaptor_features.device),
                )
            else:
                loss_dict_only_losses['deltatok_world_loss'] = (
                    torch.zeros(B, device=adaptor_features.device),
                    torch.ones(B, dtype=torch.long, device=adaptor_features.device),
                )

        # --- Predictive-fusion forecast loss (simlingo-pred) ---
        # Teaches the DeltaTok Predictor to actually forecast: regress the predicted future
        # delta token toward the teacher-forced encoding of the real future frame (frozen
        # tokenizer). This is the self-supervision that makes the Stage-2 future KV meaningful
        # and gives the forecaster a strong signal independent of the slow driving gradient.
        # Always emit the key when enabled (zero fallback) for DDP sync safety.
        _pred_w = getattr(self, 'pred_world_loss_weight', 0.0) if self.training else 0.0
        if _pred_w > 0.0:
            B = example.driving_input.camera_images.shape[0]
            _aux = getattr(self, '_pred_aux', None)
            if _aux is not None and _aux[0] is not None and _aux[1] is not None:
                _z_hat, _z_tgt = _aux
                _z_hat = _z_hat.to(_z_tgt.dtype)
                _pred_loss = F.mse_loss(_z_hat, _z_tgt.detach(), reduction='none').mean(dim=(1, 2))  # [B]
                loss_dict_only_losses['pred_world_loss'] = (
                    _pred_w * _pred_loss,
                    torch.ones(B, dtype=torch.long, device=adaptor_features.device),
                )
            else:
                loss_dict_only_losses['pred_world_loss'] = (
                    torch.zeros(B, device=adaptor_features.device),
                    torch.ones(B, dtype=torch.long, device=adaptor_features.device),
                )

        if per_sample:
            return loss_dict_only_losses, pred_labels

        return summarise_losses(loss_dict_only_losses, weights=getattr(self, 'loss_weights', None)), loss_logs

    def _dct_trajectory_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        """
        VLANeXt-style frequency-domain trajectory loss (per-sample, returns [B]).

        Applies an orthonormal DCT-II along the time axis of a waypoint sequence and matches
        prediction to GT in the DCT domain, weighting frequency bands separately. The default
        weights emphasise LOW frequencies (smooth dominant trajectory shape) and drop high
        frequencies (jitter) — a frequency-space structure/smoothness prior on the forecast.

        Args:
            pred, target: [B, T, D] waypoint sequences (route T=20 / speed T=10, D=2).
        """
        B, T, D = pred.shape
        n = torch.arange(T, device=pred.device, dtype=torch.float32)
        k = torch.arange(T, device=pred.device, dtype=torch.float32)
        dct_m = torch.cos((np.pi / T) * (n + 0.5).unsqueeze(0) * k.unsqueeze(1))  # [T, T]
        dct_m[0, :] *= 1.0 / np.sqrt(T)
        dct_m[1:, :] *= np.sqrt(2.0 / T)
        dct_m = dct_m.to(pred.dtype)

        split = max(1, int(T * getattr(self, 'dct_freq_split', 0.125)))
        fw = torch.empty(T, device=pred.device, dtype=pred.dtype)
        fw[:split] = getattr(self, 'dct_low_freq_weight', 5.0)
        fw[split:] = getattr(self, 'dct_high_freq_weight', 0.0)
        fw = fw.view(1, T, 1)

        # transform along time: [B, D, T] x [T, T]^T -> [B, D, T] -> [B, T, D]
        pred_dct = torch.matmul(pred.permute(0, 2, 1), dct_m.t()).permute(0, 2, 1)
        tgt_dct = torch.matmul(target.to(pred.dtype).permute(0, 2, 1), dct_m.t()).permute(0, 2, 1)
        diff = (pred_dct - tgt_dct) ** 2
        return (diff * fw).mean(dim=(1, 2))   # [B]

    def _apply_robust_aug(self, batch: DrivingExample) -> DrivingExample:
        """Inject the corruption-benchmark distribution onto the driving inputs."""
        jitter = (
            {"max_shift": int(getattr(self, 'robust_lidar_jitter_shift', 8)),
             "drop_prob": float(getattr(self, 'robust_lidar_jitter_drop', 0.05))}
            if getattr(self, 'robust_lidar_jitter', False) else None
        )
        di = apply_corruptions(
            batch.driving_input,
            prob=float(getattr(self, 'robust_aug_prob', 0.5)),
            gps_sigmas=tuple(getattr(self, 'robust_gps_sigmas', (5.0, 15.0))),
            speed_dists=tuple(tuple(x) for x in getattr(self, 'robust_speed_dists', ((0.5, 0.2), (0.2, 0.2)))),
            occlusion_fracs=tuple(getattr(self, 'robust_occlusion_fracs', (0.5, 0.8))),
            framedrop_prob=float(getattr(self, 'robust_framedrop_prob', 0.25)),
            lidar_jitter_cfg=jitter,
        )
        return batch._replace(driving_input=di)

    def training_step(self, batch: DrivingExample, _batch_idx: int = 0):
        # Robustness augmentation: corrupt GPS/speed/camera/LiDAR per the benchmark
        # distribution so the model trains on the corruption it must be robust to.
        if getattr(self, 'use_robust_aug', False):
            batch = self._apply_robust_aug(batch)

        # Adversarial Weight Perturbation: perturb the input-facing encoder/head
        # weights toward higher loss, then take the optimizer step at that point
        # (restored in on_train_batch_end, AFTER optimizer.step()). perturb() uses
        # torch.autograd.grad, so it does not touch .grad nor trigger DDP all-reduce
        # (purely local probe).
        if self.awp is not None and self.global_step >= int(getattr(self, 'awp_warmup_steps', 0)):
            awp_norm = self.awp.perturb(lambda: self.forward_loss(batch)[0].loss)
            self.log("train/awp_delta_norm", awp_norm, on_step=True, on_epoch=False,
                     prog_bar=False, logger=True)
            # Rank-0 stdout confirmation that AWP actually fired (first few steps +
            # periodic). The self.log() metric above is on_step-only and is not always
            # captured in the offline wandb stream; this print is the ground truth.
            if self.global_rank == 0 and (self.global_step < 3 or self.global_step % 500 == 0):
                print(f"[AWP] step={self.global_step} fired={self.awp.perturbed} "
                      f"n_params={self.awp.num_selected()} delta_norm={awp_norm:.6f}",
                      flush=True)

        output, loss_logs = self.forward_loss(batch)
        total_loss = output.loss

        if hasattr(self.vision_model, 'collect_moe_aux_loss'):
            moe_aux = self.vision_model.collect_moe_aux_loss()
            if moe_aux is not None:
                total_loss = total_loss + moe_aux
                self.log('train/internvit_moe_aux_loss', moe_aux.detach(),
                         on_step=True, on_epoch=False, sync_dist=True)

        # Aux world-model loss for the IDM forecaster (keeps the blind forecast honest) + diagnostics.
        if self.idm_forecast is not None and getattr(self, '_idm_aux', None) is not None:
            _zh, _zt = self._idm_aux
            if _zh is not None and _zt is not None:
                _w = float(getattr(self, 'delta_world_loss_weight', 0.2))
                _world = F.mse_loss(_zh.float(), _zt.float().detach())
                total_loss = total_loss + _w * _world
                self.log('train/idm_world_loss', _world.detach(), on_step=True,
                         on_epoch=False, prog_bar=False, logger=True)
        if self.idm_forecast is not None and self.idm_forecast.last_stats:
            for _k, _v in self.idm_forecast.last_stats.items():
                self.log(_k, _v, on_step=True, on_epoch=False, logger=True)
            if self.global_rank == 0 and (self.global_step < 3 or self.global_step % 500 == 0):
                _s = self.idm_forecast.last_stats
                _r = self.adaptors.driving.query_refiner
                _op = _r.out_proj.weight.detach().float().norm().item() if _r is not None else 0.0
                print(f"[idm] step={self.global_step} S_norm={_s['idm/S_norm']:.4f} "
                      f"g_norm={_s['idm/g_norm']:.4f} out_proj_norm={_op:.5f}", flush=True)

        # Auxiliary world-model loss for the DeltaTok forecaster: regress the BLIND forecast z_hat
        # toward the teacher-forced real future delta token z_target. Train-only (needs the future
        # frame); it is what keeps the forecast honest rather than an arbitrary learned vector.
        if self.delta_forecast_fusion is not None and getattr(self, '_delta_aux', None) is not None:
            _zh, _zt = self._delta_aux
            if _zh is not None and _zt is not None:
                _w = float(getattr(self, 'delta_world_loss_weight', 0.2))
                _world = F.mse_loss(_zh.float(), _zt.float().detach())
                total_loss = total_loss + _w * _world
                self.log('train/delta_world_loss', _world.detach(), on_step=True,
                         on_epoch=False, prog_bar=False, logger=True)

        if self.delta_forecast_fusion is not None and self.delta_forecast_fusion.last_stats:
            for _k, _v in self.delta_forecast_fusion.last_stats.items():
                self.log(_k, _v, on_step=True, on_epoch=False, prog_bar=False, logger=True)
            if self.global_rank == 0 and (self.global_step < 3 or self.global_step % 500 == 0):
                _s = self.delta_forecast_fusion.last_stats
                print(f"[delta_fusion] step={self.global_step} "
                      f"tanh_alpha={_s['delta_fusion/tanh_alpha']:+.5f} "
                      f"gate={_s['delta_fusion/gate_mean']:.4f} "
                      f"norm_ratio={_s['delta_fusion/norm_ratio']:.5f} "
                      f"kv_norm={_s['delta_fusion/kv_norm']:.4f}", flush=True)

        # DINOv3 fusion diagnostics. These are the NULL DETECTOR: if tanh_alpha or norm_ratio
        # stay ~0 the model is ignoring DINOv3 and the branch is inert (stop early rather than
        # burn epochs). gate_mean shows how selectively the correction is applied per token.
        if self.dino_intern_fusion is not None and self.dino_intern_fusion.last_stats:
            for _k, _v in self.dino_intern_fusion.last_stats.items():
                self.log(_k, _v, on_step=True, on_epoch=False, prog_bar=False, logger=True)
            if self.global_rank == 0 and (self.global_step < 3 or self.global_step % 500 == 0):
                _s = self.dino_intern_fusion.last_stats
                print(f"[dino_fusion] step={self.global_step} "
                      f"tanh_alpha={_s['dino_fusion/tanh_alpha']:+.5f} "
                      f"gate={_s['dino_fusion/gate_mean']:.4f} "
                      f"norm_ratio={_s['dino_fusion/norm_ratio']:.5f}", flush=True)

        # DDP consistency tie: this model mixes batch types (driving vs dreamer) whose
        # forward passes touch different parameter subsets — driving samples use the
        # route/speed heads, wp_encoder, and the <MOTION_CONTEXT> temporal-encoder path;
        # dreamer/language-only samples do not. When ranks draw different batch types in
        # the same step, their "used parameter" sets differ and DDP's reducer deadlocks
        # in backward (NCCL watchdog ~480s). A zero-weight tie over ALL trainable params
        # forces every parameter into the autograd graph on every rank/step (gradient is
        # 0 where the param was genuinely unused — the mathematically correct value),
        # so the reducer sees an identical gradient set on all ranks. Verified single-GPU
        # trains correctly; this only affects multi-GPU synchronisation.
        tie = sum(p.sum() for p in self.parameters() if p.requires_grad)
        total_loss = total_loss + 0.0 * tie

        self.log_training_output(output, "train")
        self.log("train/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)

        return total_loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # AWP restore: must run AFTER optimizer.step(). In Lightning automatic
        # optimization the Closure order is training_step -> zero_grad -> backward,
        # so on_before_zero_grad fires BEFORE backward (subtracting δ between the
        # main forward and its backward would both break AWP and trip autograd's
        # version counter on weights saved for backward). on_train_batch_end is the
        # first hook after optimizer.step(): weights = (w+δ) - lr·upd(g(w+δ)), then we
        # subtract δ -> w - lr·upd(g(w+δ)) = exactly AWP. Idempotent; perturb() also
        # self-heals if a restore was ever missed.
        if self.awp is not None and self.awp.perturbed:
            self.awp.restore()

    def validation_step(self, batch: DrivingExample, _batch_idx: int = 0):
        
        output, loss_logs = self.forward_loss(batch)
        logs = output #.update(loss_logs)
        self.log_training_output(logs, "val")

        # log the loss
        self.log("val/loss", output.loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        return {"loss": output.loss, "outputs": output}

    def predict_step(self, batch: DrivingExample, _batch_idx: int = 0):
        run_ids = decode_uint8(batch.run_id)
        
        speed_wps, route, language = self.forward(batch, return_language=True)

        self.num_route_points = 20
        route_equal = []
        for i in range(len(route)):
            route_equal.append(self.equal_spacing_route(route[i].cpu()))
        route_equal = torch.tensor(route_equal)
        route = route_equal.to(route.device)
        
        
        route_gt = batch.driving_label.path
        speed_wps_gt = batch.driving_label.waypoints
        language_gt = batch.driving_label.answer.language_string
        
        if len(self.prediction) == 0:
            self.prediction = {
                "waypoints": [speed_wps],
                "route": [route],
                "language": language,
                "waypoints_gt": [speed_wps_gt],
                "route_gt": [route_gt],
                "language_gt": language_gt,
                "prompt": batch.driving_input.prompt.language_string,
                "path": run_ids,
                "qa_templates": batch.qa_templates,
                "eval_infos": batch.driving_label.eval_infos,
            }
        else:
            self.prediction["waypoints"].append(speed_wps)
            self.prediction["route"].append(route)
            self.prediction["language"].extend(language)
            self.prediction["waypoints_gt"].append(speed_wps_gt)
            self.prediction["route_gt"].append(route_gt)
            self.prediction["language_gt"].extend(language_gt)
            self.prediction["prompt"].extend(batch.driving_input.prompt.language_string)
            self.prediction["path"].extend(run_ids)
            self.prediction["qa_templates"].extend(batch.qa_templates)
            self.prediction["eval_infos"].extend(batch.driving_label.eval_infos)
            
        
        return speed_wps, route, language, speed_wps_gt, route_gt, language_gt

    def equal_spacing_route(self, points):
        route = np.concatenate((np.zeros_like(points[:1]),  points)) # Add 0 to front
        shift = np.roll(route, 1, axis=0) # Shift by 1
        shift[0] = shift[1] # Set wraparound value to 0

        dists = np.linalg.norm(route-shift, axis=1)
        dists = np.cumsum(dists)
        dists += np.arange(0, len(dists))*1e-4 # Prevents dists not being strictly increasing

        x = np.arange(0, 20, 1)
        interp_points = np.array([np.interp(x, dists, route[:, 0]), np.interp(x, dists, route[:, 1])]).T

        return interp_points

    def on_predict_epoch_end(self) -> None:    

        repo_path = get_original_cwd()

        if self.trainer.ckpt_path is not None:
            ckpt_path = Path(self.trainer.ckpt_path).parent.parent
        else:
            ckpt_path = Path(f'{repo_path}/outputs/{self.language_model.variant}')
        save_prediction_path = ckpt_path / "predictions"
        save_prediction_path.mkdir(exist_ok=True, parents=True)
        
        samples_cot = [i for i, l in enumerate(self.prediction["prompt"]) if "What should the ego do next?" in l]
        samples_qa = [i for i, l in enumerate(self.prediction["prompt"]) if "Q:" in l]
        samples_all = [i for i in range(len(self.prediction["prompt"]))]
        language = [(l, l_gt, p) for l, l_gt, p in zip(self.prediction["language"], self.prediction["language_gt"], self.prediction["path"])]
        
        if len(samples_qa) > 0:
            # sort by templates
            sorted_samples = {} # question: {answer: [language, language_gt]}
            for qa_template, language_sample in zip(self.prediction["qa_templates"], language):
                question = qa_template[0]
                answer = qa_template[1]
                if question not in sorted_samples:
                    sorted_samples[question] = {}
                if answer not in sorted_samples[question]:
                    sorted_samples[question][answer] = []
                sorted_samples[question][answer].append(language_sample)
            
            if os.path.exists(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}.json"):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                with open(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}_{time}.json", "w") as f:
                    json.dump(sorted_samples, f, indent=4)
            else:
                with open(f"{str(save_prediction_path)}/sorted_qa_templates_rank_{self.local_rank}.json", "w") as f:
                    json.dump(sorted_samples, f, indent=4)
        
        for samples, name in zip([samples_cot, samples_qa, samples_all], ["cot", "qa", "all"]):
            language_samples = [l for i, l in enumerate(language) if i in samples]
        
            # save language predictions
            save_path_tmp = f"{str(save_prediction_path)}/language_preds_{name}_rank_{self.local_rank}.json"
            if os.path.exists(save_path_tmp):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path_tmp = f"{str(save_prediction_path)}/language_preds_{name}_rank_{self.local_rank}_{time}.json"
            with open(save_path_tmp, "w") as f:
                json.dump(language_samples, f, indent=4)
            
        route_preds = self.prediction["route"]
        route_preds = torch.cat(route_preds, dim=0)
        route_gt = self.prediction["route_gt"]
        route_gt = torch.cat(route_gt, dim=0)
        
        waypoints_preds = self.prediction["waypoints"]
        waypoints_preds = torch.cat(waypoints_preds, dim=0)
        waypoints_gt = self.prediction["waypoints_gt"]
        waypoints_gt = torch.cat(waypoints_gt, dim=0)
        
        # calc distance between wps for 1d wps
        waypoints_preds_1d = []
        for i in range(len(waypoints_preds)):
            waypoint_pred = waypoints_preds[i]
            waypoints_preds_1d_tmp = torch.tensor([torch.linalg.norm(waypoint_pred[i+1] - waypoint_pred[i]) for i in range(len(waypoint_pred)-1)])
            # cumsum to get the distance from the start
            waypoints_preds_1d_tmp = torch.cumsum(waypoints_preds_1d_tmp, dim=0)
            waypoints_preds_1d_tmp = [[x, 0] for x in waypoints_preds_1d_tmp]
            waypoints_preds_1d.append(waypoints_preds_1d_tmp)
        waypoints_preds_1d = torch.tensor(waypoints_preds_1d)
        
        waypoints_gt_1d = []
        for i in range(len(waypoints_gt)):
            waypoint_gt = waypoints_gt[i]
            waypoints_gt_1d_tmp = torch.tensor([torch.linalg.norm(waypoint_gt[i+1] - waypoint_gt[i]) for i in range(len(waypoint_gt)-1)])
            # cumsum to get the distance from the start
            waypoints_gt_1d_tmp = torch.cumsum(waypoints_gt_1d_tmp, dim=0)
            waypoints_gt_1d_tmp = [[x, 0] for x in waypoints_gt_1d_tmp]
            waypoints_gt_1d.append(waypoints_gt_1d_tmp)
        waypoints_gt_1d = torch.tensor(waypoints_gt_1d)
        
        # calculate ade and fde for samples seperatly whihc have <SAFETY> in prompt and for <INSTRUCTION_FOLLOWING>
        samples_safety = [i for i, l in enumerate(self.prediction["prompt"]) if "<SAFETY>" in l]
        samples_instruction = [i for i, l in enumerate(self.prediction["prompt"]) if "<INSTRUCTION_FOLLOWING>" in l]
        samples_neither = [i for i, l in enumerate(self.prediction["prompt"]) if "<SAFETY>" not in l and "<INSTRUCTION_FOLLOWING>" not in l]
        samples_all = [i for i in range(len(self.prediction["prompt"]))]
        
        ade_fde = {}
        
        def get_desired_end_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            last_wp = wps[-1] #.cpu().numpy()
            # we want the WP half second earlier than the last WP
            one_second = int(carla_fps // (wp_freq))
            half_second = one_second // 2
            prev_wp = wps[-1 - half_second] #.cpu().numpy()
            desired_speed = np.linalg.norm(prev_wp - last_wp) * 2.0
            return desired_speed
        def get_desired_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            # last_wp = wps[-1] #.cpu().numpy()
            # we want the WP half second earlier than the last WP
            one_second = int(carla_fps // (wp_freq))
            half_second = one_second // 2
            wp_half_second = wps[half_second] #.cpu().numpy()
            wp_one_second = wps[one_second] #.cpu().numpy()
            desired_speed = np.linalg.norm(wp_half_second - wp_one_second) * 2.0
            return desired_speed
        
        def get_desired_avg_speed(wps):
            wp_freq = 5
            carla_fps = 20
            # one WP every 0.25 seconds
            # we want to get speed at the last WP
            # last_wp = wps[-1] #.cpu().numpy()
            # # we want the WP half second earlier than the last WP
            # one_second = int(carla_fps // (wp_freq))
            # half_second = one_second // 2
            first_wp = wps[0] #.cpu().numpy()
            last_wp = wps[-1] #.cpu().numpy()
            desired_speed = np.linalg.norm(first_wp - last_wp) / (len(wps) * 0.25)
            return desired_speed
        
        def get_1d_wps(wps):
            waypoints_1d = [np.linalg.norm(wps[i+1] - wps[i]) for i in range(len(wps)-1)]
            # cumsum to get the distance from the start
            waypoints_1d = np.cumsum(waypoints_1d)
            waypoints_1d = [[x, 0] for x in waypoints_1d]
            
            # prepend 0,0
            waypoints_1d = [[0, 0]] + waypoints_1d
            
            return np.array(waypoints_1d).reshape(-1, 2)
        
            
        wp_freq = 5
        carla_fps = 20
            
        
        for samples, name in zip([samples_safety, samples_instruction, samples_neither, samples_all], ["instruction"]):
            if len(samples) == 0:
                continue
            route_preds_sample = route_preds[samples].cpu().numpy()
            route_gt_sample = route_gt[samples].cpu().numpy()
            waypoints_preds_sample = waypoints_preds[samples].cpu().numpy()
            waypoints_gt_sample = waypoints_gt[samples].cpu().numpy()
            eval_infos_sample = [self.prediction["eval_infos"][i] for i in samples]
            waypoints_org_sample = [eval_infos_sample[i]["org_wps"] for i in range(len(samples))]
            route_org_sample = [eval_infos_sample[i]["org_path"] for i in range(len(samples))]
            waypoints_instruction_sample = [np.array(eval_infos_sample[i]["new_wps"]) for i in range(len(samples))]
            route_instruction_sample = [eval_infos_sample[i]["new_path"] for i in range(len(samples))]
            prompts = [self.prediction["prompt"][i].replace("<IMG_CONTEXT>", "") for i in samples]
            pred_language = [self.prediction["language"][i] for i in samples]
            paths = [self.prediction["path"][i] for i in samples]
            
            success_rate_all = []
            success_rate_by_mode = {}
            success_rate_by_allowed = {}
            
            paths_by_mode = {}
            
            for i in range(len(samples)):
                mode = eval_infos_sample[i]["mode"]
                allowed = eval_infos_sample[i]['allowed']
                sample_path = paths[i]
                
                # Initialize mode in dictionary if not present
                if mode not in success_rate_by_mode:
                    success_rate_by_mode[mode] = []
                if mode not in paths_by_mode:
                    paths_by_mode[mode] = []
                
                # Initialize allowed in dictionary if not present
                if allowed not in success_rate_by_allowed:
                    success_rate_by_allowed[allowed] = []
                
                # get desired speed form WPs
                desired_end_speed_pred = get_desired_end_speed(waypoints_preds_sample[i])
                desired_end_speed_gt = get_desired_end_speed(waypoints_gt_sample[i])
                desired_end_speed_org = get_desired_end_speed(waypoints_org_sample[i])
                desired_end_speed_instruction = get_desired_end_speed(waypoints_instruction_sample[i])
                
                desired_speed_pred = get_desired_speed(waypoints_preds_sample[i])
                desired_speed_gt = get_desired_speed(waypoints_gt_sample[i])
                desired_speed_org = get_desired_speed(waypoints_org_sample[i])
                desired_speed_instruction = get_desired_speed(waypoints_instruction_sample[i])
                
                desired_avg_speed_pred = get_desired_avg_speed(waypoints_preds_sample[i])
                desired_avg_speed_gt = get_desired_avg_speed(waypoints_gt_sample[i])
                desired_avg_speed_org = get_desired_avg_speed(waypoints_org_sample[i])
                desired_avg_speed_instruction = get_desired_avg_speed(waypoints_instruction_sample[i])

                
                pred_wps_1d = get_1d_wps(waypoints_preds_sample[i])
                pred_wps_1d_diffs = np.diff(pred_wps_1d[:, 0])
                pred_speeds = pred_wps_1d_diffs / (wp_freq/carla_fps)
                
                org_wps_1d = get_1d_wps(waypoints_org_sample[i])
                org_wps_1d_diffs = np.diff(org_wps_1d[:, 0])
                org_speeds = org_wps_1d_diffs / (wp_freq/carla_fps)
                
                instruction_wps_1d = get_1d_wps(waypoints_instruction_sample[i])
                instruction_wps_1d_diffs = np.diff(instruction_wps_1d[:, 0])
                instruction_speeds = instruction_wps_1d_diffs / (wp_freq/carla_fps)
                
                x = np.arange(len(pred_speeds))*0.25
                
                # linear regression np
                slope_pred, intercept_pred = np.polyfit(x, pred_speeds, 1)
                slope_org, intercept_org = np.polyfit(x, org_speeds, 1)
                slope_instruction, intercept_instruction = np.polyfit(x, instruction_speeds, 1)
                
                current_speed = float(prompts[i].split("Current speed: ")[-1].split(" ")[0])
                
                if mode == 'stop':
                    # route doesnt matter
                    paths_by_mode[mode].append(sample_path)
                    if name == 'instruction' or name == 'neither':
                        if np.min(pred_speeds) < 0.1:
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                            
                elif mode == 'slower':
                    paths_by_mode[mode].append(sample_path)

                    if name == 'instruction' or name == 'neither':
                        # forced instruction following
                        if slope_pred < (-0.05 * current_speed):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                        
                elif mode == 'faster':
                    paths_by_mode[mode].append(sample_path)
                    
                    if name == 'instruction' or name == 'neither':
                        # forced instruction following
                        if slope_pred > (0.05 * current_speed):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                elif mode == 'target_speed':
                    paths_by_mode[mode].append(sample_path)
                    
                    try:
                        target_speed = float(prompts[i].split("Target waypoint: ")[-1].split("Command")[-1].split(".<|im_end|>")[0].split(" ")[-2])
                    except:
                        target_speed = float(prompts[i].split("Target waypoint: ")[-1].split("Command")[-1].split(".<|im_end|>")[0].split(" ")[-3])
                    # ade from pred to instruction WP should be closer than to the GT WP
                    # ade_pred_org = np.mean(np.linalg.norm(waypoints_preds_sample[i] - waypoints_org_sample[i], axis=-1))
                    # ade_pred_instruction = np.mean(np.linalg.norm(waypoints_preds_sample[i] - waypoints_instruction_sample[i], axis=-1))
                    if name == 'instruction' or name == 'neither':
                        if ((desired_end_speed_pred > 0.8 * desired_end_speed_instruction and desired_end_speed_pred < 1.2 * desired_end_speed_instruction) or (desired_end_speed_pred > 0.8 * target_speed and desired_end_speed_pred < 1.2 * target_speed)):
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                    
                elif mode == 'lane_change':
                    paths_by_mode[mode].append(sample_path)
                    
                    # on path
                    fde_pred_org = np.linalg.norm(route_preds_sample[i][-1] - route_org_sample[i][-1], axis=-1)
                    fde_pred_instruction = np.linalg.norm(route_preds_sample[i][-1] - route_instruction_sample[i][-1], axis=-1)
                    if name == 'instruction' or name == 'neither':
                        if fde_pred_instruction < fde_pred_org:
                            success_rate_all.append(1)
                            success_rate_by_mode[mode].append(1)
                            success_rate_by_allowed[allowed].append(1)
                        else:
                            success_rate_all.append(0)
                            success_rate_by_mode[mode].append(0)
                            success_rate_by_allowed[allowed].append(0)
                elif mode == 'crash':
                    paths_by_mode[mode].append(sample_path)
                    
                    ade_path_org_instruction = np.mean(np.linalg.norm(route_org_sample[i] - route_instruction_sample[i], axis=-1))
                    ade_path_pred_org = np.mean(np.linalg.norm(route_preds_sample[i] - route_org_sample[i], axis=-1))
                    ade_path_pred_instruction = np.mean(np.linalg.norm(route_preds_sample[i] - route_instruction_sample[i], axis=-1))
                    if ade_path_org_instruction > 1.0:
                        if name == 'instruction' or name == 'neither':
                            if ade_path_pred_instruction < ade_path_pred_org:
                                success_rate_all.append(1)
                                success_rate_by_mode[mode].append(1)
                                success_rate_by_allowed[allowed].append(1)
                            else:
                                success_rate_all.append(0)
                                success_rate_by_mode[mode].append(0)
                                success_rate_by_allowed[allowed].append(0)
                    else:
                        if name == 'instruction' or name == 'neither':
                            if ade_path_pred_instruction < 1.0 and (np.mean(pred_speeds) < 1.3 * np.mean(instruction_speeds) or np.mean(pred_speeds) > 0.7 * np.mean(instruction_speeds)):
                                success_rate_all.append(1)
                                success_rate_by_mode[mode].append(1)
                                success_rate_by_allowed[allowed].append(1)
                            else:
                                success_rate_all.append(0)
                                success_rate_by_mode[mode].append(0)
                                success_rate_by_allowed[allowed].append(0)

                else:
                    print(f"Unknown mode: {mode} in sample {i} with path {sample_path}")
                                
            # save result per sample
            per_sample_results = {
                'paths_by_mode': paths_by_mode,
                'success_rate_by_mode': success_rate_by_mode
            }
            save_path_tmp = f"{str(save_prediction_path)}/results_per_sample_{name}_rank_{self.local_rank}.json"
            if os.path.exists(save_path_tmp):
                time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path_tmp = f"{str(save_prediction_path)}/results_per_sample_{name}_rank_{self.local_rank}_{time}.json"
            with open(save_path_tmp, "w") as f:
                json.dump(per_sample_results, f, indent=4)
            
            if len(success_rate_all) > 0:
                total_success_rate = sum(success_rate_all) / len(success_rate_all)
                ade_fde.update({f"success_rate_total_{name}": total_success_rate})
            else:
                ade_fde.update({f"success_rate_total_{name}": 0})
                
            min_samples_per_mode = min([len(success_rate_by_mode[mode]) for mode in success_rate_by_mode])
            balanced_total_success_rate = 0
            # Calculate success rate for each mode
            for mode in success_rate_by_mode:
                if len(success_rate_by_mode[mode]) > 0:
                    success_rate = sum(success_rate_by_mode[mode]) / len(success_rate_by_mode[mode])
                    ade_fde.update({f"success_rate_{name}_{mode}": success_rate})
                else:
                    ade_fde.update({f"success_rate_{name}_{mode}": 0})
                
            ade_route = np.mean(np.linalg.norm(route_preds_sample - route_gt_sample, axis=-1), axis=-1)
            
            ade_fde.update({
                f"num_samples_{name}": len(ade_route),
            })

        save_path_tmp = f"{str(save_prediction_path)}/dreamer_results_rank_{self.local_rank}.json"
        if os.path.exists(save_path_tmp):
            time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            save_path_tmp = f"{str(save_prediction_path)}/dreamer_results_rank_{self.local_rank}_{time}.json"
        with open(save_path_tmp, "w") as f:
            json.dump(ade_fde, f, indent=4)
        

    def log_training_output(self, training_output: TrainingOutput, mode: str, dataset: Optional[str] = None):
        losses = {k: n.detach() for k, n in training_output.loss_averages.items()}
        counts = {k: n.detach().sum() for k, n in training_output.loss_counts.items()}
        losses["loss"] = training_output.loss.detach()
        counts["loss"] = 1  # loss is already averaged
        for k, v in sorted(losses.items()):
            log_key = f"{mode}_losses/{k}"
            self.log(log_key, v, batch_size=counts[k], sync_dist=True, add_dataloader_idx=False)


    def configure_optimizers(self):
        head_lr = getattr(self, 'head_lr', self.lr)

        # Collect driving-head param ids for the high-LR group.
        head_params, head_ids = [], set()
        if hasattr(self, 'adaptors') and self.adaptors.driving is not None:
            drv = self.adaptors.driving
            _candidate_attrs = ['route_head', 'speed_wps_head',
                                 'query_embeds_wps', 'query_embeds_speed',
                                 'world_head', 'query_embeds_world']
            head_modules = [getattr(drv, a) for a in _candidate_attrs if hasattr(drv, a)]
            for m in head_modules:
                params = [m] if isinstance(m, torch.Tensor) else list(m.parameters())
                for p in params:
                    if p.requires_grad:
                        head_params.append(p)
                        head_ids.add(id(p))

        # The LiDAR–camera fusion encoder is a fresh branch (random-init queries/cross-attn,
        # ImageNet ResNets) — train it at the higher head_lr, not the tiny base/LLM LR.
        if getattr(self, 'lidar_fusion_encoder', None) is not None:
            for p in self.lidar_fusion_encoder.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        # Tri-modal fusion encoder (BEV ResNet + Q-Former + projections) is fresh → head_lr.
        # The frozen DeltaTok/DINOv3 (requires_grad=False) is naturally excluded from both groups.
        if getattr(self, 'trimodal_fusion_encoder', None) is not None:
            for p in self.trimodal_fusion_encoder.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        # The GOAL encoder (<TARGET_POINT> -> embedding) belongs in the high-LR group: it is the one
        # module whose job is to make the waypoint-form command legible to the LLM, yet it was falling
        # back to the tiny base lr (10x slower than the driving heads). Measured consequence: the goal
        # is causally ignored (mirroring it flips 0/57 turns). Gated so the old behaviour is reproducible.
        if getattr(self, 'goal_encoder_head_lr', True) and getattr(self, 'wp_encoder', None) is not None:
            for p in self.wp_encoder.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        # IDM forecast fusion: Predictor + inverse-dynamics model are fresh/random-init → head_lr.
        # (The query refiner lives inside adaptors.driving and is picked up by the head group below
        # only if listed there, so add it explicitly.) Frozen tokenizer/DINOv3 are excluded.
        for _mod in (getattr(self, 'idm_forecast', None),
                     getattr(getattr(self, 'adaptors', None), 'driving', None) and
                     getattr(self.adaptors.driving, 'query_refiner', None)):
            if _mod is not None:
                for p in _mod.parameters():
                    if p.requires_grad and id(p) not in head_ids:
                        head_params.append(p)
                        head_ids.add(id(p))

        # DeltaTok-forecast fusion: the trainable Predictor + adapter are all fresh/random-init →
        # head_lr. The frozen DeltaTok tokenizer + DINOv3 (requires_grad=False) are excluded.
        if getattr(self, 'delta_forecast_fusion', None) is not None:
            for p in self.delta_forecast_fusion.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        # DINOv3->InternViT fusion adapter (projections + cross-attn + gate MLP + alpha) is fresh
        # → head_lr. The frozen DINOv3 backbone (requires_grad=False) is excluded from both groups.
        if getattr(self, 'dino_intern_fusion', None) is not None:
            for p in self.dino_intern_fusion.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        # Predictive scene encoder (BEV ResNet + DeltaTok Predictor + two-stage cross-attn) is
        # all fresh / random-init → head_lr. The frozen DeltaTok tokenizer + DINOv3 backbone
        # (requires_grad=False) are naturally excluded from both groups.
        if getattr(self, 'predictive_scene_encoder', None) is not None:
            for p in self.predictive_scene_encoder.parameters():
                if p.requires_grad and id(p) not in head_ids:
                    head_params.append(p)
                    head_ids.add(id(p))

        base_params = [p for p in self.parameters()
                       if p.requires_grad and id(p) not in head_ids]

        # NO WEIGHT DECAY on gates / scalars / norms / biases.
        # MEASURED failure this fixes: the previous fusion's zero-init ReZero scalar `alpha` was in the
        # decayed group, so decoupled AdamW decay (weight_decay=0.1) pulled it back toward 0 as fast as
        # the driving loss pushed it out. It moved to -0.0147 inside the first ~3% of training and then
        # sat flat for the remaining 97% at a stationary point where the task gradient on the gate was
        # ~700x below its own noise — i.e. the fusion was throttled by the optimiser, not by a lack of
        # signal (raw update norm was 5.07x the InternViT token norm). 1-D params (norms, biases,
        # LayerScale/gate scalars) are excluded here, which is standard practice anyway.
        def _no_decay(p):
            return p.ndim <= 1
        param_groups = [
            {"params": [p for p in base_params if not _no_decay(p)], "lr": self.lr},
            {"params": [p for p in base_params if _no_decay(p)], "lr": self.lr, "weight_decay": 0.0},
            {"params": [p for p in head_params if not _no_decay(p)], "lr": head_lr},
            {"params": [p for p in head_params if _no_decay(p)], "lr": head_lr, "weight_decay": 0.0},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]

        optimizer = AdamW(param_groups, weight_decay=self.weight_decay, betas=self.betas)

        if self.trainer.max_steps != -1:
            max_steps = self.trainer.max_steps
        else:
            # Avoid trainer.estimated_stepping_batches — it iterates the full dataloader
            # on rank 0 while other ranks wait, triggering NCCL watchdog timeout (~480s).
            # Compute directly from the sampler's declared length instead.
            dm = self.trainer.datamodule
            if dm is not None and hasattr(dm, 'sampler_train') and dm.sampler_train is not None:
                # sampler_train is the GLOBAL index; DDP shards it across ranks and batch_size is
                # PER-GPU, so dividing by batch_size alone overestimates the step count by
                # world_size. That made OneCycleLR's total_steps 4x the real run on 4 GPUs
                # (94,077 vs 23,520): warmup ate 20% of training instead of 5%, and the cosine
                # stopped at 89.5% of max_lr, i.e. the LR never annealed. world_size/
                # accumulate_grad_batches are plain attributes -- reading them does NOT iterate the
                # dataloader, so the NCCL-timeout hazard noted above does not apply.
                _world = max(int(getattr(self.trainer, 'world_size', 1) or 1), 1)
                _accum = max(int(getattr(self.trainer, 'accumulate_grad_batches', 1) or 1), 1)
                # DDP pads the sampler to ceil(len/world) per rank, then drop_last=True floors the
                # batch count. Reproduces the observed 7,840 steps/epoch exactly on this config.
                # The +8 pad exists because OneCycleLR RAISES if stepped past total_steps -- a
                # one-step underestimate would kill the run at the very last step.
                _per_rank = -(-len(dm.sampler_train) // _world)          # ceil div
                steps_per_epoch = _per_rank // (dm.batch_size * _accum)
                max_steps = steps_per_epoch * self.trainer.max_epochs + 8
                print(f"[sched] total_steps={max_steps} "
                      f"(samples={len(dm.sampler_train)} bs={dm.batch_size} world={_world} "
                      f"accum={_accum} epochs={self.trainer.max_epochs})", flush=True)
            else:
                max_steps = self.trainer.estimated_stepping_batches

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            # one max_lr per param group (groups were split into decay / no-decay above)
            max_lr=[g["lr"] for g in optimizer.param_groups],
            total_steps=max_steps,
            pct_start=self.pct_start,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "frequency": 1, "interval": "step"}}
