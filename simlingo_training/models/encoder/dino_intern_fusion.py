"""
DINOv3 -> InternViT gated cross-attention fusion (single stage, residual).

InternViT stays the MAIN visual representation: its tokens are already compatible with SimLingo
and the LLM, so they are the QUERY and the output keeps their exact shape. DINOv3 (SSL, strong
dense/spatial features) only supplies a RESIDUAL SPATIAL CORRECTION through key/value:

    query = InternViT tokens        [B, N_i, 896]
    key   = value = DINOv3 tokens   [B, N_d, 768 -> dim]

    fused = intern + tanh(alpha) * gate * update        alpha init 0  =>  fused == intern

The zero-init `alpha` (Flamingo gated-xattn / LayerScale trick) makes the module an EXACT identity
at initialisation, so a converged SimLingo checkpoint is preserved bit-for-bit at step 0 and the
fusion can only be switched on by learning. Nothing is concatenated to the LLM sequence: the token
count is unchanged (adding tokens dilutes the sparse goal signal — measured failure mode).

Both backbones are frozen. Trainable: dino_projector, intern_query_projection, cross_attention,
output_projection, gate_mlp, alpha.

IMPORTANT (normalisation): DINOv3's AutoImageProcessor rescales+normalises INTERNALLY and expects
RAW [0,255] pixels, whereas InternViT's `pixel_values` are ALREADY ImageNet-normalised. Feeding the
latter would double-normalise and produce out-of-distribution features. Callers must pass raw frames
(`driving_input.delta_frames[:, -1]`), which is what `encode_frame()` expects.
"""
import torch
import torch.nn as nn

from simlingo_training.models.encoder.deltatok_lib.dinov3 import DINOv3


class DINOInternFusion(nn.Module):
    def __init__(
        self,
        lm_hidden_size: int = 896,
        dino_dim: int = 768,
        dim: int = 512,
        num_heads: int = 8,
        backbone_name: str = "facebook/dinov3-vitb16-pretrain-lvd1689m",
        frame_size: int = 512,
        gate_hidden: int = 224,
        fast_normalize: bool = True,
    ):
        super().__init__()
        self.frame_size = frame_size
        self.lm_hidden_size = lm_hidden_size
        self.fast_normalize = fast_normalize

        # Frozen DINOv3 (its own forward is @torch.no_grad, so no graph is built).
        self.dino = DINOv3(backbone_name=backbone_name)
        for p in self.dino.parameters():
            p.requires_grad = False
        self.dino.eval()
        assert self.dino.hidden_size == dino_dim, (
            f"DINOv3 hidden size {self.dino.hidden_size} != dino_dim {dino_dim}"
        )

        # Pull the processor's own rescale/normalise constants so the on-GPU fast path is exact.
        _proc = self.dino.processor
        self._rescale_factor = float(getattr(_proc, 'rescale_factor', 1.0 / 255.0)) \
            if getattr(_proc, 'do_rescale', True) else 1.0
        self.register_buffer(
            "_pix_mean", torch.tensor(_proc.image_mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            "_pix_std", torch.tensor(_proc.image_std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False)

        # Trainable adapter.
        self.dino_projector = nn.Linear(dino_dim, dim)
        self.intern_query_projection = nn.Linear(lm_hidden_size, dim)
        self.cross_attention = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.output_projection = nn.Linear(dim, lm_hidden_size)

        self.layer_norm_intern = nn.LayerNorm(lm_hidden_size)
        self.layer_norm_update = nn.LayerNorm(lm_hidden_size)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * lm_hidden_size, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )

        # Residual coefficient: zero-init => identity at step 0.
        self.alpha = nn.Parameter(torch.zeros(1))

        # Diagnostics filled on every forward (logged by the LightningModule).
        self.last_stats: dict[str, float] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.dino.eval()          # backbone stays frozen/eval regardless of module mode
        return self

    @torch.no_grad()
    def encode_frame(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: [B, 3, S, S] RAW pixels in [0, 255] (NOT ImageNet-normalised).
        Returns:
            [B, N_d, dino_dim] patch tokens of the current frame (prefix/register tokens stripped).

        The HF AutoImageProcessor path (DINOv3.forward) round-trips the batch GPU->CPU->numpy->GPU
        every step, which is a real throughput cost at 512x512. `fast_normalize` reproduces it
        exactly on-GPU: rescale by 1/255 then (x - mean) / std with the processor's own constants
        (verified numerically equal — see test_dino_fusion.py).
        """
        assert frames.dim() == 4, f"expected [B,3,S,S], got {tuple(frames.shape)}"
        assert frames.shape[1] == 3, f"expected 3 channels, got {frames.shape[1]}"

        if not self.fast_normalize:
            feats = self.dino(frames.float().unsqueeze(1))     # [B, 1, N_d, dino_dim]
            return feats[:, 0]

        x = frames.float()
        if self._pix_mean.device != x.device:
            self._pix_mean = self._pix_mean.to(x.device)
            self._pix_std = self._pix_std.to(x.device)
        x = (x * self._rescale_factor - self._pix_mean) / self._pix_std
        out = self.dino.backbone(x).last_hidden_state[:, self.dino.num_prefix_tokens:]
        return out

    def forward(self, intern_tokens: torch.Tensor, dino_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            intern_tokens: [B, N_i, lm_hidden_size]  InternViT tokens (already projected to LLM dim)
            dino_features: [B, N_d, dino_dim]        frozen DINOv3 patch tokens
        Returns:
            [B, N_i, lm_hidden_size] — same shape as `intern_tokens`.
        """
        assert intern_tokens.dim() == 3, f"intern_tokens must be [B,N_i,C], got {tuple(intern_tokens.shape)}"
        assert dino_features.dim() == 3, f"dino_features must be [B,N_d,D], got {tuple(dino_features.shape)}"
        assert intern_tokens.shape[-1] == self.lm_hidden_size, (
            f"intern_tokens last dim {intern_tokens.shape[-1]} != {self.lm_hidden_size}"
        )
        assert intern_tokens.shape[0] == dino_features.shape[0], (
            f"batch mismatch: intern {intern_tokens.shape[0]} vs dino {dino_features.shape[0]}"
        )

        in_dtype = intern_tokens.dtype
        work_dtype = self.dino_projector.weight.dtype
        x = intern_tokens.to(work_dtype)

        dino_tokens = self.dino_projector(dino_features.to(work_dtype))     # [B, N_d, dim]
        query = self.intern_query_projection(x)                             # [B, N_i, dim]

        dino_update, _ = self.cross_attention(
            query=query, key=dino_tokens, value=dino_tokens, need_weights=False
        )
        dino_update = self.output_projection(dino_update)                   # [B, N_i, lm_hidden]

        gate_input = torch.cat(
            [self.layer_norm_intern(x), self.layer_norm_update(dino_update)], dim=-1
        )
        gate = torch.sigmoid(self.gate_mlp(gate_input))                     # [B, N_i, 1]

        a = torch.tanh(self.alpha)
        # Cast the residual back to the input dtype so that at init (a == 0) the update is
        # EXACTLY zero and `fused` is bitwise identical to `intern_tokens`.
        fused = intern_tokens + (a * gate * dino_update).to(in_dtype)

        assert fused.shape == intern_tokens.shape, (
            f"output shape {tuple(fused.shape)} != input {tuple(intern_tokens.shape)}"
        )

        with torch.no_grad():
            i_norm = intern_tokens.float().norm(dim=-1).mean()
            u_norm = (a * gate * dino_update).float().norm(dim=-1).mean()
            self.last_stats = {
                "dino_fusion/tanh_alpha": a.detach().float().item(),
                "dino_fusion/gate_mean": gate.detach().float().mean().item(),
                "dino_fusion/norm_ratio": (u_norm / i_norm.clamp_min(1e-6)).item(),
            }

        return fused
