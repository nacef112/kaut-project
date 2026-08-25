"""
Inverse-Dynamics-Guided Future Fusion into the ACTION QUERIES (IDOL-style, adapted to SimLingo).

WHY THIS REPLACES THE VISION-TOKEN FUSION
-----------------------------------------
The previous design forecast the next frame and added a gated residual onto the 512 InternViT
<IMG_CONTEXT> tokens. Measured outcome: the update was throttled to norm_ratio ~0.01-0.04 with
tanh(alpha) settling at -0.015, i.e. the future was descriptively present but weakly coupled to the
action. That configuration is exactly the ablation row of IDOL (Zhang et al., arXiv 2605.31476) in
which the inverse-dynamics bridge is switched OFF (PDMS 87.3 vs 89.2 with IDM, 90.0 with closed-loop).

Three changes, following IDOL:
  1. INJECT INTO THE ACTION QUERIES, not the perception tokens. SimLingo already decodes driving with
     learnable query tokens (20 route + 10 speed_wps) — the analogue of IDOL's ego query. Refining
     those puts the future one cross-attention away from the trajectory head instead of behind the
     whole LLM and a multiplicative gate.
  2. DECODE MOTION, NOT APPEARANCE. An inverse-dynamics model answers "what motion is implied by the
     transition phi_t -> phi_hat_{t+1}", producing BOTH a spatial map S (WHERE the scene changes) and
     a pooled global vector g (WHAT changes overall). IDOL notes pooled-only is too coarse for planning.
  3. ALIGN HORIZON k TO WAYPOINT k. With K forecast horizons, query i of a group is refined by the
     transition covering its own time slice, so temporal correspondence is structural, not learned.

The forecast itself stays BLIND (the Predictor rolls forward from past z-tokens only; the real future
frame is used solely as a train-time target elsewhere) and the DeltaTok tokenizer + DINOv3 stay frozen.

Identity at init: the residual output projections are zero-initialised, so a warm-started checkpoint is
reproduced exactly at step 0 (no tanh(alpha) gate, so nothing throttles the update once it starts to learn).
"""
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from simlingo_training.models.encoder.predictive_fusion_encoder import DeltaForecaster


class InverseDynamicsModel(nn.Module):
    """(phi_t, phi_hat_{t+1}) -> (S, g).

    S [B, N, dim] : per-position "spatial dynamics map"  -> WHERE the scene is about to change
    g [B, dim]    : pooled "global dynamics feature"     -> WHAT the overall transition is
    """

    def __init__(self, feat_dim: int = 768, dim: int = 256, mlp_ratio: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(2 * feat_dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, phi_t: torch.Tensor, phi_next: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert phi_t.shape == phi_next.shape, f"{tuple(phi_t.shape)} vs {tuple(phi_next.shape)}"
        h = self.in_proj(torch.cat([phi_t, phi_next], dim=-1))     # [B, N, dim]
        h = h + self.mlp(self.norm(h))
        S = self.out_norm(h)                                        # spatial dynamics map
        g = S.mean(dim=1)                                           # global dynamics feature
        return S, g


class QueryMotionRefiner(nn.Module):
    """IDOL Eq. 8-9 adapted: refine action queries with the inverse-dynamics signal.

        spatial branch : q <- q + W_out( CrossAttn( LN(q), S, S ) )   # WHERE
        global  branch : q <- q + MLP( [q ; g] )                      # WHAT (calibration)

    Both residual paths end in a ZERO-INITIALISED linear, so at step 0 this is an exact identity and a
    warm-started checkpoint is preserved bit-for-bit.
    """

    def __init__(self, q_dim: int = 896, m_dim: int = 256, num_heads: int = 8,
                 use_goal_kv: bool = True, use_speed_kv: bool = True):
        super().__init__()
        self.norm_q = nn.LayerNorm(q_dim)
        self.q_proj = nn.Linear(q_dim, m_dim)
        self.attn = nn.MultiheadAttention(m_dim, num_heads, batch_first=True)
        self.out_proj = nn.Linear(m_dim, q_dim)

        # GOAL AS KEY/VALUE. The navigation goal already reaches the LLM correctly (verified at
        # tensor level: wp_encoder output present at both <TARGET_POINT> slots, surviving the
        # sequence permutation, and causally live). But its ONLY route to the trajectory heads is
        # ~24 layers of LLM self-attention, and that route is measurably dead: mirroring the goal
        # flips the predicted turn in 0/57 cases for the fusion model and 0/58 for the plain
        # baseline. A defect shared by both models is architectural, not a property of either fusion.
        # So the goal is given the SAME one-attention path the motion feature gets: each action
        # query attends over [ predicted-motion map ; goal ] and can ask directly
        # "given where I am heading, which part of the predicted motion matters to me?".
        # IMPORTANT: the goal gets its OWN cross-attention, it is NOT concatenated into the motion
        # key/value set. Measured reason: concatenating gives 2 goal keys against 1024 motion keys,
        # so a shared softmax hands the goal ~0.2% of the attention mass at init and the queries
        # barely move when the goal changes (measured max|delta| = 1.1e-4). That is the same
        # dilution that makes the goal inert at the LLM level (512 vision tokens vs 2 goal tokens),
        # reproduced one layer down. Separate branches cannot outvote each other: the goal update is
        # computed over goal keys only and then ADDED, exactly as IDOL keeps its spatial and global
        # branches separate rather than concatenating them.
        self.use_goal_kv = use_goal_kv
        if use_goal_kv:
            # LayerNorm on the incoming goal embedding. wp_encoder is fed RAW metres (measured
            # |x| ~ 82-190 m) through Linear(2->64) with norm_layer=None, so its output scale is
            # poorly conditioned. We do NOT touch wp_encoder itself — changing it would stop the 6
            # RenzKa `wp_encoder.*` keys from loading and break identity-at-init. Normalising here,
            # inside a branch that is new anyway, fixes the conditioning with no checkpoint conflict.
            self.norm_goal_in = nn.LayerNorm(q_dim)
            self.goal_proj = nn.Linear(q_dim, m_dim)
            self.norm_qg = nn.LayerNorm(q_dim)
            self.q_proj_g = nn.Linear(q_dim, m_dim)
            self.attn_goal = nn.MultiheadAttention(m_dim, num_heads, batch_first=True)
            self.out_proj_goal = nn.Linear(m_dim, q_dim)
            nn.init.zeros_(self.out_proj_goal.weight); nn.init.zeros_(self.out_proj_goal.bias)

        # SPEED as its own conditioning branch. Speed currently reaches the model ONLY as a rounded
        # string in the prompt ("Current speed: 4.1 m/s"), yet the speed_wps head regresses waypoint
        # SPACING and spacing IS speed. That is the same sparse-signal-in-a-dense-stream pathology we
        # measured for the goal, unfixed for speed. Fourier features give the MLP a usable basis for a
        # scalar; a separate branch keeps it from competing with 1024 motion keys.
        self.use_speed_kv = use_speed_kv
        if use_speed_kv:
            self.speed_bands = 8
            self.speed_mlp = nn.Sequential(
                nn.Linear(1 + 2 * self.speed_bands, m_dim), nn.GELU(), nn.Linear(m_dim, m_dim))
            self.norm_qs = nn.LayerNorm(q_dim)
            self.q_proj_s = nn.Linear(q_dim, m_dim)
            self.out_proj_speed = nn.Linear(m_dim, q_dim)
            nn.init.zeros_(self.out_proj_speed.weight); nn.init.zeros_(self.out_proj_speed.bias)

        self.norm_g = nn.LayerNorm(q_dim)
        self.mlp_g = nn.Sequential(
            nn.Linear(q_dim + m_dim, q_dim), nn.GELU(), nn.Linear(q_dim, q_dim)
        )

        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.mlp_g[-1].weight); nn.init.zeros_(self.mlp_g[-1].bias)

    def forward(self, q: torch.Tensor, S: torch.Tensor, g: torch.Tensor,
                goal: Optional[torch.Tensor] = None,
                speed: Optional[torch.Tensor] = None) -> torch.Tensor:
        """q [B, n, q_dim] | S [B, N, m_dim] | g [B, m_dim] | goal [B, n_g, q_dim] (optional)
        -> [B, n, q_dim] (same shape)."""
        assert q.dim() == 3 and S.dim() == 3 and g.dim() == 2
        w = self.q_proj.weight.dtype
        qi = q.to(w)

        # branch 1 — predicted MOTION (where the scene is about to change)
        upd, _ = self.attn(self.q_proj(self.norm_q(qi)), S.to(w), S.to(w), need_weights=False)
        q = q + self.out_proj(upd).to(q.dtype)

        # branch 2 — GOAL, its own attention so 1024 motion keys cannot drown 2 goal keys
        if self.use_goal_kv and goal is not None:
            gk = self.goal_proj(self.norm_goal_in(goal.to(w)))               # [B, n_g, m]
            gu, _ = self.attn_goal(self.q_proj_g(self.norm_qg(q.to(w))), gk, gk,
                                   need_weights=False)
            q = q + self.out_proj_goal(gu).to(q.dtype)

        # branch 3 — EGO SPEED (scalar -> Fourier features -> broadcast conditioning)
        if self.use_speed_kv and speed is not None:
            sp = speed.to(w).reshape(q.shape[0], 1)                       # [B,1] m/s
            spn = sp / 15.0                                              # ~unit scale for driving
            freqs = torch.arange(self.speed_bands, device=sp.device, dtype=sp.dtype)
            ang = spn * (2.0 ** freqs) * 3.141592653589793
            feat = torch.cat([spn, torch.sin(ang), torch.cos(ang)], dim=-1)   # [B, 1+2B]
            su = self.speed_mlp(feat).unsqueeze(1).expand(-1, q.shape[1], -1) # [B, n, m]
            su = su * self.q_proj_s(self.norm_qs(q.to(w)))                    # query-modulated
            q = q + self.out_proj_speed(su).to(q.dtype)

        gexp = g.to(w).unsqueeze(1).expand(-1, q.shape[1], -1)
        q = q + self.mlp_g(torch.cat([self.norm_g(q.to(w)), gexp], dim=-1)).to(q.dtype)
        return q


class IDMForecastFusion(nn.Module):
    """Frozen DeltaTok forecaster + inverse-dynamics model producing (S, g) per horizon.

    forward pass (all blind — no future frame is consumed):
        frames [B, T, 3, S, S]  --frozen DINOv3-->  y  (phi_t = y[:, -1])
        Predictor (trainable)   -->  z_hat_k   -->  phi_hat_{t+k}  (frozen decoder)
        IDM(phi_{t+k-1}, phi_hat_{t+k}) -> (S_k, g_k)

    Returns S [B, K, N, dim] and g [B, K, dim]; K=1 is the single-horizon case.
    """

    def __init__(
        self,
        deltatok_ckpt: str = "",
        backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        predictor_layers: int = 6,
        predictor_heads: int = 12,
        num_horizons: int = 1,
        idm_dim: int = 256,
        feat_dim: int = 768,
        predictor_init_ckpt: str = "",
        mask_bonnet_frac: float = 0.0,
    ):
        super().__init__()
        self.num_horizons = max(1, int(num_horizons))
        self.mask_bonnet_frac = float(mask_bonnet_frac)
        # num_horizons=0 selects DeltaForecaster's single-horizon `forward`; >0 selects forecast_multi.
        self.forecaster = DeltaForecaster(
            ckpt_path=deltatok_ckpt,
            backbone_name=backbone_name,
            predictor_num_hidden_layers=predictor_layers,
            predictor_num_heads=predictor_heads,
            num_horizons=0 if self.num_horizons == 1 else self.num_horizons,
        )
        # WARM-START THE PREDICTOR. It is the largest trainable block (43M) and the one component
        # with no pretrained weights, so "does the forecast learn anything?" is the dominant risk of
        # the whole design. A Predictor trained for 275k steps on this exact task already exists in
        # the predictive-fusion run; reuse it instead of starting from noise. Keys are remapped
        # predictive_scene_encoder.forecaster.* -> forecaster.*.
        if predictor_init_ckpt:
            _sd = torch.load(predictor_init_ckpt, map_location="cpu", weights_only=False)
            _sd = _sd.get("state_dict", _sd)
            _pre = "predictive_scene_encoder.forecaster."
            _new = {k[len(_pre):]: v for k, v in _sd.items()
                    if k.startswith(_pre) and ("predictor." in k or k.endswith("q_embed"))}
            if _new:
                _m, _u = self.forecaster.load_state_dict(_new, strict=False)
                _bad = [k for k in _u]
                print(f"[idm] Predictor warm-start: loaded {len(_new)} tensors from "
                      f"{os.path.basename(predictor_init_ckpt)} (unexpected={len(_bad)})", flush=True)
            else:
                print(f"[idm] WARNING: no predictor keys found in {predictor_init_ckpt} — "
                      f"Predictor stays randomly initialised", flush=True)

        self.idm = InverseDynamicsModel(feat_dim=feat_dim, dim=idm_dim)
        self.last_stats: Dict[str, float] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.forecaster.net.eval()   # tokenizer + DINOv3 always frozen/eval
        return self

    def forward(
        self,
        frames: torch.Tensor,
        future_frame: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            frames: [B, T, 3, H, W] RAW float 0..255 past context (F_{t-...}, F_t).
            future_frame: [B,1,3,H,W] real future — TRAIN ONLY, aux world-model target. Never
                          conditions the forecast (verified by the no-leakage smoke test).
        Returns:
            S [B, K, N, idm_dim], g [B, K, idm_dim], z_hat, z_target
        """
        assert frames.dim() == 5 and frames.shape[1] >= 2, f"frames {tuple(frames.shape)}"

        if self.num_horizons == 1:
            future_emb, z_hat, z_target = self.forecaster(
                frames, future_frame=future_frame, return_aux=return_aux
            )                                                     # [B, N, 768]
            with torch.no_grad():
                phi_t = self.forecaster.net.backbone(frames[:, -1:])[:, 0]
            S, g = self.idm(phi_t.to(future_emb.dtype), future_emb)
            S, g = S.unsqueeze(1), g.unsqueeze(1)                 # [B,1,N,d], [B,1,d]
        else:
            z_multi, z_hat, z_target = self.forecaster.forecast_multi(
                frames, future_frame=future_frame, return_aux=return_aux
            )                                                     # z_multi [B, K, 768]
            with torch.no_grad():
                y = self.forecaster.net.backbone(frames)           # [B, T, N, 768]
                rope = self.forecaster.net._rope(frames)
                phi_t = y[:, -1]
            prev = phi_t
            S_list, g_list = [], []
            for k in range(self.num_horizons):
                # frozen decoder turns each predicted delta token into future patch features
                phi_k = self.forecaster.net.decode(z_multi[:, k:k + 1], prev, rope)
                S_k, g_k = self.idm(prev.to(phi_k.dtype), phi_k)
                S_list.append(S_k); g_list.append(g_k)
                prev = phi_k                                      # chain: transition k -> k+1
            S = torch.stack(S_list, dim=1)                        # [B,K,N,d]
            g = torch.stack(g_list, dim=1)                        # [B,K,d]

        # DROP THE EGO-BONNET KEYS. The 512x512 centre crop includes the bonnet band at the bottom,
        # which InternViT never sees (it is cut by cut_bottom_quarter) and which physically cannot
        # change. Measured on the previous run: those patches carried MORE residual energy (4.24)
        # than the real scene (3.13) at gap=4 and absorbed 28.6% of the attention mass. Removing
        # them hands that attention budget back to the parts of the image that can actually move.
        if self.mask_bonnet_frac > 0:
            N = S.shape[2]
            side = int(round(N ** 0.5))
            if side * side == N:
                keep_rows = max(1, int(round(side * (1.0 - self.mask_bonnet_frac))))
                S = S.reshape(S.shape[0], S.shape[1], side, side, S.shape[-1])[:, :, :keep_rows]
                S = S.reshape(S.shape[0], S.shape[1], keep_rows * side, -1)
                g = S.mean(dim=2)                      # recompute global over the kept region

        with torch.no_grad():
            self.last_stats = {
                "idm/S_norm": S.detach().float().norm(dim=-1).mean().item(),
                "idm/g_norm": g.detach().float().norm(dim=-1).mean().item(),
                "idm/n_keys": float(S.shape[2]),
            }
        return S, g, z_hat, z_target
