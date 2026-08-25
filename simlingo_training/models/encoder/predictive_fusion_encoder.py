"""
Predictive scene encoder for SimLingo (simlingo-pred).

Implements the "final proposal" architecture: the InternViT vision tokens are the
QUERY of a two-stage cross-attention that grounds them first in the current 360°
surround (LiDAR-BEV) and then in a *predicted near-future* world state forecast by
the DeltaTok world model.

    Front image  --InternViT-->  vision tokens  [B, Nv, H]  ─────────────┐ (Q)
                                                                          │
    LiDAR BEV    --ResNet-34-->  bev tokens      [B, 64, H]  ──(KV)──► Stage 1
                                                          "current-scene cross-attn"
                                                                          │
    F_{t-K..t}   --DINOv3-->  z-tokens  --Predictor-->  z_hat_{t+1}       │
                                  └--DeltaTok.decode--> future_emb [B,P,H]│ (KV)
                                                                     Stage 2
                                                          "future-scene cross-attn"
                                                                          ▼
                                                    enriched vision tokens [B, Nv, H]
                                                                  → back to <IMG_CONTEXT>

Design notes:
  * The DeltaTok tokenizer (DINOv3 backbone + delta encoder/decoder) is FROZEN
    (finetuned on Bench2Drive, val recon 0.00238). Only the Predictor (a learned
    autoregressive forecaster — no pretrained weights exist), the BEV encoder and
    the two cross-attention stages are trained.
  * The forecaster is supervised by an auxiliary world-model loss: at train time the
    real future frame F_{t+1} is available, so z_hat_{t+1} is regressed toward the
    teacher-forced DeltaTok encoding of (F_t, F_{t+1}). At inference no future frame
    is needed — the Predictor rolls forward from the past z-tokens alone.
  * Cross-attention runs at the LLM hidden size H so the enrichment is a residual
    refinement of the vision tokens that the LLM already consumes.
"""
import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import timm

from simlingo_training.models.encoder.lidar_fusion_encoder import _FusionBlock
from simlingo_training.models.encoder.deltatok_lib.deltatok import DeltaTok
from simlingo_training.models.encoder.deltatok_lib.dinov3 import DINOv3
from simlingo_training.models.encoder.deltatok_lib.predictor import Predictor


class DeltaForecaster(nn.Module):
    """Frozen DeltaTok tokenizer + trainable Predictor → predicted future-frame embeddings.

    forward(frames[, future_frame]) returns:
        future_emb : [B, P, 768]  decoded predicted next-frame patch embeddings (Stage-2 KV)
        z_hat      : [B, 1, 768]  forecast future delta token   (None unless return_aux)
        z_target   : [B, 1, 768]  teacher-forced real future delta (None unless future_frame)
    """

    DELTA_DIM = 768  # DINOv3 ViT-B hidden size

    def __init__(
        self,
        ckpt_path: str,
        backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        predictor_num_hidden_layers: int = 6,
        predictor_num_heads: int = 12,
        rope_axis_sizes: Tuple[int, ...] = (60,),
        rope_unrotated_size: int = 4,
        mlp_ratio: int = 4,
        layer_scale_init: float = 1e-5,
        num_horizons: int = 0,
        num_actions: int = 0,
        horizon_offsets=None,          # frame offsets per horizon, e.g. [2,8] = 0.5s,2.0s
        incremental_horizons: bool = False,   # emit [z1, z2-z1, ...] instead of cumulative
    ):
        super().__init__()
        backbone_name = os.environ.get("DINOV3_BACKBONE", backbone_name)
        # 0 => single-horizon (legacy decode path). K>0 => multi-horizon decode-free
        # forecasting: predict K future delta tokens directly (no frozen-decoder pass).
        self.num_horizons = int(num_horizons)
        self.horizon_offsets = list(horizon_offsets) if horizon_offsets else None
        self.incremental_horizons = bool(incremental_horizons)

        # --- frozen tokenizer (DINOv3 + delta encoder/decoder) ---
        # The tokenizer's horizon count is a property of the CHECKPOINT, not of how many
        # horizons we choose to forecast. `horizon_embed` is a per-horizon decode marker and
        # the multi-horizon checkpoints ship [4, 768]; building it from `num_horizons`
        # instead made K=2 fail with
        #   "size mismatch for horizon_embed.weight: [4,768] vs [2,768]".
        # So size the tokenizer from the checkpoint and let the forecaster predict K <= that.
        sd = None
        tok_horizons = self.num_horizons
        if ckpt_path:
            sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            sd = sd.get("state_dict", sd)
            if "horizon_embed.weight" in sd:
                tok_horizons = int(sd["horizon_embed.weight"].shape[0])
                if tok_horizons != self.num_horizons:
                    print(f"[DeltaForecaster] tokenizer has {tok_horizons} horizon markers; "
                          f"forecasting K={self.num_horizons} of them "
                          f"(offsets={self.horizon_offsets})", flush=True)
        self.net = DeltaTok(backbone=DINOv3(backbone_name=backbone_name),
                            num_horizons=tok_horizons)
        if sd is not None:
            missing, unexpected = self.net.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected DeltaTok keys: {unexpected[:5]}"
            assert all("backbone" in k for k in missing), \
                f"non-backbone keys missing from DeltaTok ckpt: {[k for k in missing if 'backbone' not in k][:5]}"
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.eval()

        # --- trainable autoregressive forecaster ---
        H = self.net.backbone.hidden_size
        self.predictor = Predictor(
            backbone_hidden_size=H,
            initializer_range=self.net.backbone.initializer_range,
            rope_axis_sizes=rope_axis_sizes,
            rope_unrotated_size=rope_unrotated_size,
            layer_scale_init=layer_scale_init,
            predictor_hidden_size=H,
            predictor_num_hidden_layers=predictor_num_hidden_layers,
            predictor_num_heads=predictor_num_heads,
            mlp_ratio=mlp_ratio,
        )
        # single learnable forecast query (deterministic; best-of-many can be added later)
        self.q_embed = nn.Parameter(
            self.net.backbone.initializer_range * torch.randn(1, 1, H)
        )
        # multi-horizon: K learnable forecast queries, one per future horizon. Placed at
        # RoPE frame-positions T..T+K-1 so each attends to the past context at its horizon.
        if self.num_horizons > 0:
            self.q_embed_multi = nn.Parameter(
                self.net.backbone.initializer_range * torch.randn(1, self.num_horizons, H)
            )

        # ---- ACTION CONDITIONING -------------------------------------------------------
        # The forecast query becomes decision-specific: q_a = q_embed + action_emb[a], i.e.
        # "what will the scene look like if the ego does a?" rather than the unconditional
        # "what will the scene look like?".
        #
        # Motivated by measurement, not assumption. On 600 redrive frames the BLIND
        # forecaster's residual r = z_target - z_hat is strongly action-dependent:
        #   eta^2 = 0.221 of residual variance explained by the decision class;
        #   a linear probe reads the decision out of r at 52.8% vs a 33.8% majority-class
        #   baseline (shuffled-label control: 18.9%);
        #   and per-class error is MONOTONE in speed -- A_STOP 11.11 -> A_FAST 17.42 --
        #   i.e. the information the blind model lacks IS the ego's own motion.
        #
        # ZERO-INIT is load-bearing: at step 0 action_emb contributes exactly nothing, so the
        # forecast, the fusion KV and therefore the whole policy are bit-identical to the
        # converged fdrop03 checkpoint (Driving Score 90). Conditioning can only ever be an
        # addition to that, never a silent perturbation of it.
        self.num_actions = int(num_actions)
        self.action_emb = None
        self.action_film = None
        if self.num_actions > 0:
            self.action_emb = nn.Embedding(self.num_actions, H)
            nn.init.zeros_(self.action_emb.weight)
            # SCENE-DEPENDENT conditioning. A bare per-class embedding can only add a
            # CONSTANT offset to the query, so z_hat(a) = base(s) + m_a and
            # argmin_a ||z_hat(a) - z_target|| collapses to a nearest-centroid classifier on
            # the residual -- measured 45.0% vs a 35.5% baseline, exactly the weak cousin of
            # the 52.8% linear probe. The effect of a decision has to depend on the SITUATION
            # ("accelerate" means something different behind a stopped car than on an empty
            # road), so the offset is produced from [decision ; scene summary].
            # Zero-init on the output layer keeps exact identity at step 0, so fdrop03
            # (Driving Score 90) is still preserved bit-for-bit.
            self.action_film = nn.Sequential(
                nn.LayerNorm(2 * H), nn.Linear(2 * H, 256), nn.GELU(), nn.Linear(256, H)
            )
            nn.init.zeros_(self.action_film[-1].weight)
            nn.init.zeros_(self.action_film[-1].bias)

    def _query(self, B: int, action: Optional[torch.Tensor], device,
               z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forecast query, shifted by the decision. [B,1,H] (or [B,K,H] if action is [B,K]).

        `z` is the past z-token context; when given, the decision's effect is modulated by a
        summary of it, which is what makes the K imagined futures differ in a scene-specific
        rather than a merely constant way.
        """
        q = self.q_embed.expand(B, 1, -1)
        if self.action_emb is None or action is None:
            return q
        multi = action.dim() > 1                                     # [B,K] enumeration
        a = self.action_emb(action)                                  # [B,H] or [B,K,H]
        if multi:
            q = q.expand(-1, a.shape[1], -1)
        else:
            a = a.unsqueeze(1)                                       # [B,1,H]
        if self.action_film is not None and z is not None:
            ctx = z.mean(dim=1, keepdim=True).to(a.dtype)            # [B,1,H] scene summary
            ctx = ctx.expand(-1, a.shape[1], -1)
            a = a + self.action_film(torch.cat([a, ctx], dim=-1))
        return q + a.to(q.dtype)

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()  # tokenizer + backbone always frozen/eval
        return self

    def _tokenize(self, frames: torch.Tensor):
        """frames [B,T,3,H,W] (float, 0..255) -> (z[B,T,768], y[B,T,P,768], rope)."""
        y = self.net.backbone(frames)                                   # [B,T,P,768]
        x_black = self.net.backbone(torch.zeros_like(frames[:, :1]))[:, 0]  # [B,P,768]
        rope = self.net._rope(frames)
        z = self.net.tokenize_offline(x_black, y, rope).squeeze(2)      # [B,T,768]
        return z, y, rope

    def forward(
        self,
        frames: torch.Tensor,
        future_frame: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        action: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            frames:       [B, T, 3, H, W] context frames (F_{t-T+1} .. F_t), float 0..255.
            future_frame: [B, 1, 3, H, W] real F_{t+1} (train only) for the aux target.
            action:       [B] decision per sample, or None for the unconditional forecast.
                          With zero-init action_emb, passing an action changes nothing until
                          the embedding has been trained -- so the DS-90 policy is preserved.
        Returns:
            future_emb [B, P, 768], z_hat [B,1,768]|None, z_target [B,1,768]|None
        """
        B, T = frames.shape[0], frames.shape[1]

        with torch.no_grad():
            z, y, rope = self._tokenize(frames)        # z:[B,T,768], y:[B,T,P,768]

        # forecast the next delta token from the past z-tokens (RoPE over frame index)
        q = self._query(B, action, frames.device, z=z)
        n_q = q.shape[1]
        pos_k = (torch.arange(T, device=frames.device, dtype=torch.float)[None].expand(B, -1),)
        pos_q = (torch.full((B, n_q), float(T), device=frames.device),)
        z_hat = self.predictor(q, z, None, pos_q, pos_k)               # [B,n_q,768] (grad → predictor)

        # decode predicted future delta into future-frame patch embeddings (frozen decoder)
        future_emb = self.net.decode(z_hat, y[:, -1], rope)            # [B,P,768]

        z_target = None
        if future_frame is not None:
            with torch.no_grad():
                # [:, -1], NOT [:, 0]. The dataset returns the future pair ordered
                # [F_t (older), F_{t+gap} (newer)] (dataset_base.py:678-682), so index 0 is
                # the CURRENT frame and z_target would become encode(F_t, F_t) -- a
                # near-constant "nothing moved" token. driving.py:596 avoids this by slicing
                # [:, -1:] before calling, but any caller passing the raw [B,2,...] pair silently
                # regressed toward that constant: it made an action-free 768-param bias score
                # +84.6% "improvement", and produced a spurious action-monotone residual that
                # was really just -(predicted motion). Taking [:, -1] here is correct for BOTH
                # callers ([B,1,...] -> its only frame; [B,2,...] -> F_{t+gap}).
                yf = self.net.backbone(future_frame)[:, -1]           # [B,P,768]
                z_target = self.net.encode(y[:, -1], yf, rope)        # [B,1,768] real future delta

        if return_aux:
            return future_emb, z_hat, z_target
        return future_emb, None, z_target

    def forecast_multi(
        self,
        frames: torch.Tensor,
        future_frame: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """Decode-free MULTI-HORIZON forecast: predict K future delta tokens directly in
        the tokenizer's latent space (no frozen-decoder pass — faster, and the horizon
        Q-Former downstream consumes these latents).

        Args:
            frames:       [B, T, 3, H, W] context frames (F_{t-T+1}..F_t), float 0..255.
            future_frame: [B, 1, 3, H, W] real F_{t+1} (train only) for the horizon-1 aux loss.
        Returns:
            z_hat_multi [B, K, 768] predicted future delta tokens,
            z_hat1 [B,1,768]|None (horizon-1 forecast, for the world loss),
            z_target [B,1,768]|None (real horizon-1 delta, train only).
        """
        B, T = frames.shape[0], frames.shape[1]
        K = self.num_horizons

        with torch.no_grad():
            z, y, rope = self._tokenize(frames)                # z:[B,T,768], y:[B,T,P,768]

        q = self.q_embed_multi.expand(B, -1, -1)               # [B, K, 768]
        pos_k = (torch.arange(T, device=frames.device, dtype=torch.float)[None].expand(B, -1),)
        # Horizon RoPE positions. The default T..T+K-1 spaces horizons ONE saved frame apart
        # (0.25 s at 4 fps), which is why they came out near-identical: measured over 60
        # windows, ||z_target|| was FLAT across t+1..t+4 (34.4 -> 33.1, x0.96) and the
        # cumulative targets had pairwise cos = +0.960. Explicit offsets let the horizons sit
        # far enough apart to actually differ, e.g. [2, 8] = 0.5 s and 2.0 s.
        _off = getattr(self, 'horizon_offsets', None) or list(range(1, K + 1))
        pos_q = (torch.tensor([float(T - 1 + o) for o in _off[:K]],
                              device=frames.device, dtype=torch.float)[None].expand(B, -1),)
        z_hat_multi = self.predictor(q, z, None, pos_q, pos_k)  # [B, K, 768] (grad → predictor)

        z_hat1 = z_hat_multi[:, :1] if return_aux else None     # horizon-1 forecast for aux loss

        # INCREMENTAL residuals. Each z_hat is a delta from the CURRENT frame, so the K
        # horizons are cumulative and correlated by construction: z(t+8) contains everything
        # in z(t+2) plus a little more. Measured cumulative pairwise cos = +0.960 -- the
        # Q-Former was being fed one horizon's information K times -- versus -0.162 for
        # successive differences. Emitting [z_1, z_2 - z_1, ...] is what makes each horizon
        # carry NEW information. Horizon 1 is untouched, so `z_hat1` and the aux world loss
        # that supervises it against the real horizon-1 delta are unaffected.
        if getattr(self, 'incremental_horizons', False) and K > 1:
            z_hat_multi = torch.cat(
                [z_hat_multi[:, :1], z_hat_multi[:, 1:] - z_hat_multi[:, :-1]], dim=1)
        z_target = None
        if future_frame is not None:
            with torch.no_grad():
                yf = self.net.backbone(future_frame)[:, -1]     # [B, P, 768]  -- see forward()
                z_target = self.net.encode(y[:, -1], yf, rope)  # [B, 1, 768] real horizon-1 delta
        return z_hat_multi, z_hat1, z_target


class _QFormerBlock(nn.Module):
    """Pre-norm Q-Former block: query self-attention (the futures/queries interact) →
    query→future cross-attention (pool the K horizons) → MLP."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_sa(q)
        q = q + self.self_attn(qn, qn, qn)[0]      # queries interact
        q = q + self.cross(self.norm_q(q), kv, kv)[0]  # queries pool the K future horizons
        q = q + self.mlp(self.norm_mlp(q))
        return q


class FutureQFormer(nn.Module):
    """BLIP-2-style Q-Former over the K predicted future-horizon latents. A set of M
    learnable queries self-attend (so the horizons interact through the shared bottleneck)
    and cross-attend to the K future tokens (+ per-horizon positional embedding), producing
    M compact future-summary tokens for the Stage-2 vision cross-attention."""

    def __init__(self, dim: int, num_queries: int = 64, num_layers: int = 4,
                 num_heads: int = 8, max_horizons: int = 16):
        super().__init__()
        self.query = nn.Parameter(0.02 * torch.randn(1, num_queries, dim))
        self.horizon_pos = nn.Parameter(0.02 * torch.randn(1, max_horizons, dim))
        self.blocks = nn.ModuleList([_QFormerBlock(dim, num_heads) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, future_tokens: torch.Tensor) -> torch.Tensor:
        """future_tokens [B, K, dim] -> [B, num_queries, dim]."""
        B, K, _ = future_tokens.shape
        kv = future_tokens + self.horizon_pos[:, :K]
        q = self.query.expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv)
        return self.out_norm(q)


class PredictiveSceneEncoder(nn.Module):
    """Owns BEV encoder + DeltaForecaster + two-stage cross-attention.

    Two access points:
      * encode_context(lidar_bev, frames, future_frame) -> (bev_tok, future_kv, z_hat, z_target)
        computed once per step, before the InternViT image encoder runs.
      * fuse_vision(vision_tokens, bev_tok, future_kv) -> enriched vision tokens
        applied on the InternViT tokens inside the image encoder.
    """

    def __init__(
        self,
        lm_hidden_size: int,
        deltatok_ckpt: str,
        deltatok_backbone: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        lidar_in_channels: int = 1,
        lidar_arch: str = "resnet34",
        num_heads: int = 8,
        stage1_layers: int = 2,
        stage2_layers: int = 2,
        predictor_num_hidden_layers: int = 6,
        predictor_num_heads: int = 12,
        multi_horizon: bool = False,
        num_horizons: int = 4,
        qformer_queries: int = 64,
        qformer_layers: int = 4,
        num_actions: int = 0,          # >0 enables action-conditioned forecasting (zero-init)
        horizon_offsets=None,
        incremental_horizons: bool = False,
    ):
        super().__init__()
        H = lm_hidden_size

        # MULTI-HORIZON: forecast K future latents (decode-free) and pool them with a
        # Q-Former before Stage-2 (the futures interact, then interact with the current
        # scene). num_horizons=0 in the forecaster keeps the legacy single-frame decode path.
        self.multi_horizon = multi_horizon
        self.num_horizons = num_horizons if multi_horizon else 0

        # --- BEV (360° surround occupancy) encoder ---
        self.lidar_encoder = timm.create_model(
            lidar_arch, pretrained=False, in_chans=lidar_in_channels, features_only=True
        )
        l_ch = self.lidar_encoder.feature_info[-1]["num_chs"]
        self.bev_proj = nn.Linear(l_ch, H)

        # --- predicted-future branch ---
        self.forecaster = DeltaForecaster(
            ckpt_path=deltatok_ckpt,
            backbone_name=deltatok_backbone,
            predictor_num_hidden_layers=predictor_num_hidden_layers,
            predictor_num_heads=predictor_num_heads,
            num_horizons=self.num_horizons,
            num_actions=int(num_actions),
            horizon_offsets=horizon_offsets,
            incremental_horizons=incremental_horizons,
        )
        self.future_proj = nn.Linear(self.forecaster.DELTA_DIM, H)
        self.future_norm = nn.LayerNorm(H)
        self.bev_norm = nn.LayerNorm(H)

        # --- future Q-Former over the K predicted horizons (multi-horizon only) ---
        self.future_qformer = (
            FutureQFormer(H, num_queries=qformer_queries, num_layers=qformer_layers,
                          num_heads=num_heads, max_horizons=max(16, num_horizons))
            if multi_horizon else None
        )

        # --- two-stage cross-attention (Q = vision tokens, at LLM hidden size) ---
        self.stage1 = nn.ModuleList([_FusionBlock(H, num_heads) for _ in range(stage1_layers)])
        self.stage2 = nn.ModuleList([_FusionBlock(H, num_heads) for _ in range(stage2_layers)])

    # ---- step 1: heavy modality encoders (called once, before the LLM image encoder) ----
    def encode_context(
        self,
        lidar_bev: torch.Tensor,
        frames: torch.Tensor,
        future_frame: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        Args:
            lidar_bev:    [B, C, 256, 256] BEV occupancy histogram in [0,1]
            frames:       [B, T, 3, Hf, Wf] DeltaTok context frames (float 0..255)
            future_frame: [B, 1, 3, Hf, Wf] real F_{t+1} (train only)
        Returns:
            bev_tok   [B, 64, H], future_kv [B, P, H], z_hat [B,1,768]|None, z_target [B,1,768]|None
        """
        B = lidar_bev.shape[0]
        lf = self.lidar_encoder(lidar_bev.float())[-1]                 # [B, Cl, 8, 8]
        bev_tok = self.bev_norm(self.bev_proj(lf.flatten(2).transpose(1, 2)))  # [B, 64, H]

        if self.multi_horizon:
            # decode-free: predict K future delta tokens, project, Q-Former-pool them.
            z_hat_multi, z_hat, z_target = self.forecaster.forecast_multi(
                frames, future_frame=future_frame, return_aux=return_aux
            )                                                          # z_hat_multi:[B,K,768]
            future_tok = self.future_norm(self.future_proj(z_hat_multi.float()))  # [B, K, H]
            future_kv = self.future_qformer(future_tok)               # [B, M, H]
        else:
            future_emb, z_hat, z_target = self.forecaster(
                frames, future_frame=future_frame, return_aux=return_aux
            )
            future_kv = self.future_norm(self.future_proj(future_emb.float()))     # [B, P, H]
        return bev_tok, future_kv, z_hat, z_target

    # ---- step 2: enrich vision tokens (called inside the InternViT image encoder) ----
    def fuse_vision(
        self,
        vision_tokens: torch.Tensor,
        bev_tok: torch.Tensor,
        future_kv: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            vision_tokens: [B, Nv, H] InternViT tokens (the Q)
            bev_tok:       [B, 64, H] (Stage-1 KV)
            future_kv:     [B, P, H]  (Stage-2 KV)
        Returns:
            [B, Nv, H] enriched vision tokens (residual refinement)
        """
        q = vision_tokens
        for blk in self.stage1:                 # current-scene: vision attends to BEV
            q = blk(q, bev_tok)
        for blk in self.stage2:                 # future-scene: attends to predicted future
            q = blk(q, future_kv)
        return q
