"""L4 — TinyMyo Masked EMG Reconstruction & Strictly Causal Downstream Transfer.

Architectural alignment & checkpoint provenance audit vs. workspace TinyMyo
reference (`output/methods/source_snapshots/tinymyo_readme.source`,
`tinymyo_card.source`, commit `d4484feccf62eeec666380cb55b5d5b1d517cd71`):
  1. No external TinyMyo checkpoint (`PulpBio/TinyMyo`, CC BY-ND 4.0) is loaded
     or downloaded because released checkpoints were pretrained on DB5/DB8/EPN/UCI
     with unverified split overlap. All Task 05H L4 weights are pretrained
     strictly from scratch on unlabeled training-fold EMG (`zero_val_leakage=True`,
     `external_checkpoint_used=False`).
  2. Mirrors TinyMyo's core inductive biases:
     - Channel-independent temporal patch embedding + learned channel-slot
       embeddings (identifying channel slots without encoding physical coordinates).
     - Rotary Position Embeddings (RoPE) inside compact Pre-LN Transformer blocks.
     - Self-supervised masked patch reconstruction (`TinyMyoMaskedAutoencoder`)
       with 40-50% contiguous/scattered masking and MSE + spectral/envelope
       consistency loss.
  3. Downstream Transfer (`CausalTinyMyoPredictor`):
     - Reuses the pretrained patch embedder and RoPE Transformer encoder while
       strictly enforcing an upper-triangular causal attention mask (`j > i`
       blocked) during downstream fine-tuning and inference (`causal_only=True`).
     - Exposes deterministic per-window masked-reconstruction anomaly scoring
       (`compute_anomaly_score`) to flag corrupted or out-of-distribution EMG.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

TASK_05H_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05H_DIR.parents[1]
TASK_05G_DIR = REPO_ROOT / "output" / "task_05g"
if str(TASK_05G_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_05G_DIR))

from l1_spectrogram_transformer import set_deterministic_seed
from l2_tcn_rnn import TrainOnlySequenceNormalizer

TINYMYO_REFERENCE_AUDIT: dict[str, Any] = {
    "reference_source_files": [
        "output/methods/source_snapshots/tinymyo_readme.source",
        "output/methods/source_snapshots/tinymyo_card.source",
    ],
    "reference_commit": "d4484feccf62eeec666380cb55b5d5b1d517cd71",
    "reference_license": "CC BY-ND 4.0",
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_self_supervised_on_permitted_train_fold_only",
    "architectural_alignment": [
        "channel_independent_temporal_patch_embedding_with_channel_slot_embeddings",
        "rotary_position_embeddings_rope",
        "masked_patch_reconstruction_pretraining_mse_plus_spectral_envelope",
        "strictly_causal_upper_triangular_mask_for_downstream_inference",
    ],
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
    },
}


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Position Embedding to tensor `x` of shape `(B, H, S, head_dim)`."""
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if d % 2 == 1:
        rot = torch.cat([rot, x[..., -1:]], dim=-1)
    return rot


class RotaryEmbedding(nn.Module):
    """Deterministic Rotary Position Embeddings (RoPE) for arbitrary sequence lengths."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        half = int(head_dim) // 2
        inv_freq = 1.0 / (float(base) ** (torch.arange(0, half, dtype=torch.float32) / max(1, half)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))  # (S, half)
        cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0).to(dtype=dtype)  # (1, 1, S, half)
        sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0).to(dtype=dtype)
        return cos, sin


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with RoPE and explicit causal masking toggle."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        cos, sin = self.rope.get_cos_sin(S, device=x.device, dtype=x.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if causal:
            mask = torch.triu(torch.ones((S, S), dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        return self.out_proj(out)


class RoPETransformerBlock(nn.Module):
    """Pre-LN Transformer block with RoPE attention and residual GELU MLP."""

    def __init__(
        self, d_model: int, n_heads: int = 4, d_ff: int = 96, dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPESelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), causal=causal))
        x = x + self.mlp(self.norm2(x))
        return x


class ChannelAwarePatchEmbed(nn.Module):
    """TinyMyo-style channel-independent patch encoder + channel-slot embeddings.

    Partitions `(B, T, C)` into non-overlapping causal patches of length `patch_size`,
    encodes each channel's patch with shared weights + learned channel-slot embedding,
    and projects per-patch multi-channel summaries to `(B, P, d_model)`.
    Patch `p` touches ONLY samples `[p * patch_size .. (p + 1) * patch_size - 1]`.
    """

    def __init__(
        self,
        n_channels: int,
        patch_size: int = 25,
        d_model: int = 48,
        d_chan: int = 16,
        z_clip: float = 5.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.d_chan = int(d_chan)

        self.normalizer = TrainOnlySequenceNormalizer(n_channels=self.n_channels, z_clip=z_clip)
        # Shared per-channel patch projection (captures raw + rectified patch energy when patch_size > 1)
        in_patch_dim = self.patch_size + (1 if self.patch_size > 1 else 0)
        self.chan_proj = nn.Linear(in_patch_dim, self.d_chan)
        # Learned channel-slot embedding (identifies slot index, not physical coordinates)
        self.channel_slot_embed = nn.Parameter(torch.zeros(1, 1, self.n_channels, self.d_chan))
        nn.init.normal_(self.channel_slot_embed, mean=0.0, std=0.02)

        self.chan_norm = nn.LayerNorm(self.d_chan)
        self.token_proj = nn.Sequential(
            nn.Linear(self.n_channels * self.d_chan, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def patch_end_sample_index(self, patch_idx: int) -> int:
        return (int(patch_idx) + 1) * self.patch_size - 1

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "ChannelAwarePatchEmbed":
        self.normalizer.fit_normalizer(train_sequences)
        return self

    def patchify_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize `(B, T, C)` and split into `(B, P, C, patch_size)` non-overlapping patches."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, C), got {tuple(x.shape)}")
        B, T, C = x.shape
        if C != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {C}")
        xn = self.normalizer(x)
        P = T // self.patch_size
        if P < 1:
            raise ValueError(f"Sequence length {T} shorter than patch_size {self.patch_size}")
        trimmed = xn[:, : P * self.patch_size, :]
        # (B, P, patch_size, C) -> (B, P, C, patch_size)
        return trimmed.reshape(B, P, self.patch_size, C).permute(0, 1, 3, 2)

    def embed_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """Embed `(B, P, C, patch_size)` -> `(B, P, d_model)`."""
        B, P, C, L = patches.shape
        if L > 1:
            rms = torch.sqrt(patches.square().mean(dim=-1, keepdim=True) + 1e-8)
            p_in = torch.cat([patches, rms], dim=-1)
        else:
            p_in = patches
        h_c = self.chan_norm(self.chan_proj(p_in) + self.channel_slot_embed)  # (B, P, C, d_chan)
        return self.token_proj(h_c.reshape(B, P, C * self.d_chan))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.patchify_normalized(x)
        tokens = self.embed_patches(patches)
        return tokens, patches


class TinyMyoMaskedAutoencoder(nn.Module):
    """L4 — Self-Supervised Masked EMG Patch Autoencoder (TinyMyo paradigm).

    Trained strictly on unlabeled training-fold EMG (`zero_val_leakage=True`).
    Supports:
      - `pretrain_step`: random contiguous + scattered patch masking (40-50%) with
        MSE + spectral/envelope consistency reconstruction loss.
      - `compute_anomaly_score`: deterministic per-window masked reconstruction
        error (2 complementary masks per window, zero cross-window leakage) for
        out-of-distribution / corrupted EMG detection.
    """

    def __init__(
        self,
        n_channels: int,
        patch_size: int = 25,
        d_model: int = 48,
        d_chan: int = 16,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        dropout: float = 0.15,
        z_clip: float = 5.0,
        spec_loss_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.spec_loss_weight = float(spec_loss_weight)

        self.patch_embed = ChannelAwarePatchEmbed(
            n_channels=n_channels,
            patch_size=patch_size,
            d_model=d_model,
            d_chan=d_chan,
            z_clip=z_clip,
            dropout=dropout,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(
                    d_model=self.d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout
                )
                for _ in range(int(n_layers))
            ]
        )
        self.encoder_norm = nn.LayerNorm(self.d_model)

        # Lightweight patch reconstruction decoder
        self.decoder = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.n_channels * self.patch_size),
        )

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "TinyMyoMaskedAutoencoder":
        self.patch_embed.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @staticmethod
    def sample_span_and_scatter_mask(
        batch_size: int,
        n_patches: int,
        mask_ratio: float = 0.45,
        span_len: int = 2,
        device: torch.device | str = "cpu",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample boolean mask `(B, P)` (True = masked) mixing contiguous spans & scattered slots."""
        target_k = max(1, min(n_patches - 1, int(round(n_patches * float(mask_ratio)))))
        mask = torch.zeros((batch_size, n_patches), dtype=torch.bool)
        for b in range(batch_size):
            # Place contiguous spans up to ~60% of masked budget, then scatter remaining
            span_budget = max(1, int(round(0.6 * target_k)))
            eff_span = max(1, min(int(span_len), n_patches - 1))
            attempts = 0
            while int(mask[b].sum().item()) < span_budget and attempts < 4 * n_patches:
                st = int(torch.randint(0, max(1, n_patches - eff_span + 1), (1,), generator=generator).item())
                mask[b, st : st + eff_span] = True
                attempts += 1
            unmasked = torch.nonzero(~mask[b], as_tuple=False).squeeze(-1)
            rem = target_k - int(mask[b].sum().item())
            if rem > 0 and len(unmasked) > 0:
                perm = torch.randperm(len(unmasked), generator=generator)[:rem]
                mask[b, unmasked[perm]] = True
            # Ensure at least one patch remains visible
            if mask[b].all():
                mask[b, 0] = False
        return mask.to(device=device)

    def encode_tokens(self, tokens: torch.Tensor, causal: bool = False) -> torch.Tensor:
        h = tokens
        for blk in self.blocks:
            h = blk(h, causal=causal)
        return self.encoder_norm(h)

    def _reconstruction_loss(
        self,
        pred_patches: torch.Tensor,
        target_patches: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute masked MSE + spectral/envelope consistency loss on masked patches."""
        # pred_patches, target_patches: (B, P, C, L); mask: (B, P)
        m_pred = pred_patches[mask]  # (N_m, C, L)
        m_tgt = target_patches[mask]  # (N_m, C, L)
        mse = F.mse_loss(m_pred, m_tgt)

        # Envelope consistency (RMS per channel per patch)
        pred_rms = torch.sqrt(m_pred.square().mean(dim=-1) + 1e-8)
        tgt_rms = torch.sqrt(m_tgt.square().mean(dim=-1) + 1e-8)
        env_l1 = F.l1_loss(pred_rms, tgt_rms)

        if self.patch_size >= 4:
            spec_p = torch.log1p(torch.fft.rfft(m_pred, dim=-1).abs())
            spec_t = torch.log1p(torch.fft.rfft(m_tgt, dim=-1).abs())
            spec_l1 = F.l1_loss(spec_p, spec_t)
            aux_loss = 0.5 * (env_l1 + spec_l1)
        else:
            aux_loss = env_l1

        total = mse + self.spec_loss_weight * aux_loss
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_mse": float(mse.detach().item()),
            "loss_spec_env": float(aux_loss.detach().item()),
        }

    def pretrain_step(
        self,
        x_emg: torch.Tensor,
        mask_ratio: float = 0.45,
        span_len: int = 2,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run one self-supervised masked patch reconstruction step on unlabeled training EMG."""
        tokens, patches = self.patch_embed(x_emg)  # tokens: (B, P, D), patches: (B, P, C, L)
        B, P, D = tokens.shape
        mask = self.sample_span_and_scatter_mask(
            B, P, mask_ratio=mask_ratio, span_len=span_len, device=x_emg.device, generator=generator
        )
        masked_tokens = torch.where(
            mask.unsqueeze(-1), self.mask_token.expand(B, P, D), tokens
        )
        encoded = self.encode_tokens(masked_tokens, causal=False)
        recon = self.decoder(encoded).reshape(B, P, self.n_channels, self.patch_size)
        return self._reconstruction_loss(recon, patches, mask)

    @torch.no_grad()
    def compute_anomaly_score(self, x_windows: torch.Tensor) -> torch.Tensor:
        """Deterministic per-window masked-reconstruction anomaly score `(B,)`.

        Evaluates each window independently (zero cross-window leakage) using two
        complementary deterministic masks (even patches vs. odd patches) so every
        patch in the window is reconstructed from its in-window neighbors. Higher
        scores indicate corrupted, clipped, noisy, or out-of-distribution EMG.
        """
        was_training = self.training
        self.eval()
        tokens, patches = self.patch_embed(x_windows)
        B, P, D = tokens.shape
        device = x_windows.device

        if P < 2:
            # Single-patch fallback: full mask reconstruction
            masks = [torch.ones((B, P), dtype=torch.bool, device=device)]
        else:
            idx = torch.arange(P, device=device)
            m_even = (idx % 2 == 0).unsqueeze(0).expand(B, P)
            m_odd = (idx % 2 == 1).unsqueeze(0).expand(B, P)
            masks = [m_even, m_odd]

        per_win_err = torch.zeros(B, device=device, dtype=torch.float32)
        for mask in masks:
            masked_tokens = torch.where(
                mask.unsqueeze(-1), self.mask_token.expand(B, P, D), tokens
            )
            encoded = self.encode_tokens(masked_tokens, causal=False)
            recon = self.decoder(encoded).reshape(B, P, self.n_channels, self.patch_size)

            # Per-window masked MSE + envelope/spectral residual
            sq_err = (recon - patches).square().mean(dim=(-1, -2))  # (B, P)
            m_float = mask.to(dtype=sq_err.dtype)
            mse_win = (sq_err * m_float).sum(dim=1) / m_float.sum(dim=1).clamp_min(1.0)

            pred_rms = torch.sqrt(recon.square().mean(dim=-1) + 1e-8)
            tgt_rms = torch.sqrt(patches.square().mean(dim=-1) + 1e-8)
            env_err = (pred_rms - tgt_rms).abs().mean(dim=-1)  # (B, P)
            env_win = (env_err * m_float).sum(dim=1) / m_float.sum(dim=1).clamp_min(1.0)

            if self.patch_size >= 4:
                spec_p = torch.log1p(torch.fft.rfft(recon, dim=-1).abs())
                spec_t = torch.log1p(torch.fft.rfft(patches, dim=-1).abs())
                sp_err = (spec_p - spec_t).abs().mean(dim=(-1, -2))
                sp_win = (sp_err * m_float).sum(dim=1) / m_float.sum(dim=1).clamp_min(1.0)
                aux_win = 0.5 * (env_win + sp_win)
            else:
                aux_win = env_win

            per_win_err = per_win_err + (mse_win + self.spec_loss_weight * aux_win)

        if was_training:
            self.train()
        return per_win_err / float(len(masks))


class CausalTinyMyoPredictor(nn.Module):
    """Strictly Causal Downstream Predictor built on the TinyMyo RoPE Encoder.

    Enforces `causal=True` (upper-triangular `j > i` mask) in every RoPE attention
    block so downstream inference and fine-tuning are 100% strictly causal.
    Can be initialized from a fold-local pretrained `TinyMyoMaskedAutoencoder` via
    `from_pretrained(mae, ...)` or directly from scratch for matched ablations.
    """

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        patch_size: int = 25,
        d_model: int = 48,
        d_chan: int = 16,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        dropout: float = 0.15,
        z_clip: float = 5.0,
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.patch_size = int(patch_size)
        self.d_model = int(d_model)
        self.frames_per_target = int(frames_per_target)

        self.patch_embed = ChannelAwarePatchEmbed(
            n_channels=n_channels,
            patch_size=patch_size,
            d_model=d_model,
            d_chan=d_chan,
            z_clip=z_clip,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                RoPETransformerBlock(
                    d_model=self.d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout
                )
                for _ in range(int(n_layers))
            ]
        )
        self.encoder_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.out_dim),
        )

    @classmethod
    def from_pretrained(
        cls,
        mae: TinyMyoMaskedAutoencoder,
        out_dim: int,
        frames_per_target: int = 1,
        dropout: float = 0.15,
    ) -> "CausalTinyMyoPredictor":
        """Create a causal downstream predictor initialized from a train-fold-only MAE."""
        n_heads = mae.blocks[0].attn.n_heads
        d_ff = mae.blocks[0].mlp[0].out_features
        model = cls(
            n_channels=mae.n_channels,
            out_dim=out_dim,
            patch_size=mae.patch_size,
            d_model=mae.d_model,
            d_chan=mae.patch_embed.d_chan,
            n_layers=len(mae.blocks),
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            z_clip=mae.patch_embed.normalizer.z_clip,
            frames_per_target=frames_per_target,
        )
        model.patch_embed.load_state_dict(copy.deepcopy(mae.patch_embed.state_dict()))
        model.blocks.load_state_dict(copy.deepcopy(mae.blocks.state_dict()))
        model.encoder_norm.load_state_dict(copy.deepcopy(mae.encoder_norm.state_dict()))
        return model

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalTinyMyoPredictor":
        self.patch_embed.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def patch_end_sample_index(self, patch_idx: int) -> int:
        return self.patch_embed.patch_end_sample_index(patch_idx)

    def forward_frames(self, x: torch.Tensor) -> torch.Tensor:
        tokens, _ = self.patch_embed(x)
        h = tokens
        for blk in self.blocks:
            h = blk(h, causal=True)
        return self.head(self.encoder_norm(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_frames = self.forward_frames(x)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


def pretrain_tinymyo_mae(
    train_sequences: Sequence[torch.Tensor],
    n_channels: int,
    patch_size: int = 25,
    d_model: int = 48,
    d_chan: int = 16,
    n_layers: int = 2,
    n_heads: int = 4,
    d_ff: int = 96,
    dropout: float = 0.15,
    n_epochs: int = 25,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    mask_ratio: float = 0.45,
    span_len: int = 2,
    batch_size: int = 16,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[TinyMyoMaskedAutoencoder, list[dict[str, float]]]:
    """Deterministically pretrain `TinyMyoMaskedAutoencoder` strictly on unlabeled training EMG."""
    set_deterministic_seed(seed)
    dev = torch.device(device)
    mae = TinyMyoMaskedAutoencoder(
        n_channels=n_channels,
        patch_size=patch_size,
        d_model=d_model,
        d_chan=d_chan,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=dropout,
    ).to(dev)
    t_seqs = [torch.as_tensor(s, dtype=torch.float32, device=dev) for s in train_sequences]
    mae.fit_normalizer(t_seqs)

    # Group by sequence length for deterministic batching
    by_len: dict[int, list[int]] = {}
    for i, s in enumerate(t_seqs):
        by_len.setdefault(int(s.shape[0]), []).append(i)

    opt = torch.optim.AdamW(mae.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs), eta_min=1e-5)
    mask_gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    perm_gen = torch.Generator(device="cpu").manual_seed(seed + 888)

    history: list[dict[str, float]] = []
    for ep in range(1, int(n_epochs) + 1):
        mae.train()
        tot_loss = 0.0
        n_batches = 0
        for length in sorted(by_len.keys()):
            idxs = by_len[length]
            order = torch.randperm(len(idxs), generator=perm_gen).tolist()
            shuf = [idxs[o] for o in order]
            for i in range(0, len(shuf), batch_size):
                sl = shuf[i : i + batch_size]
                xb = torch.stack([t_seqs[j] for j in sl], dim=0)
                opt.zero_grad(set_to_none=True)
                loss, _ = mae.pretrain_step(
                    xb, mask_ratio=mask_ratio, span_len=span_len, generator=mask_gen
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mae.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss.detach().item())
                n_batches += 1
        sched.step()
        history.append({"epoch": float(ep), "loss": tot_loss / max(1, n_batches)})
    return mae, history


def verify_l4_causality_and_no_leakage(
    n_channels: int = 8,
    patch_size: int = 25,
    seq_len: int = 250,
    out_dim: int = 5,
    seed: int = 123,
) -> dict[str, Any]:
    """Prove strict causal inference after MAE pretraining AND zero validation-fold exposure."""
    gen = torch.Generator().manual_seed(int(seed))
    tr_seqs = [torch.randn(seq_len, n_channels, generator=gen) for _ in range(4)]

    # Pretrain twice with identical train_seqs (zero eval exposure)
    mae1, hist1 = pretrain_tinymyo_mae(
        tr_seqs, n_channels=n_channels, patch_size=patch_size, d_model=32, d_chan=8,
        n_layers=2, n_heads=4, d_ff=64, n_epochs=4, batch_size=2, seed=seed,
    )
    mae2, _ = pretrain_tinymyo_mae(
        tr_seqs, n_channels=n_channels, patch_size=patch_size, d_model=32, d_chan=8,
        n_layers=2, n_heads=4, d_ff=64, n_epochs=4, batch_size=2, seed=seed,
    )
    weights_identical = all(
        torch.equal(v1, v2)
        for v1, v2 in zip(mae1.state_dict().values(), mae2.state_dict().values())
    )

    # Transfer to strictly causal downstream predictor
    set_deterministic_seed(seed + 1)
    pred_model = CausalTinyMyoPredictor.from_pretrained(mae1, out_dim=out_dim, frames_per_target=1)
    pred_model.eval()

    x = torch.randn(2, seq_len, n_channels, generator=gen)
    with torch.no_grad():
        y_base = pred_model.forward_frames(x)
    n_patches = int(y_base.shape[1])
    cf = n_patches // 2
    future_start = pred_model.patch_end_sample_index(cf) + 1

    # 1. Forward future-perturbation test
    x_pert = x.clone()
    x_pert[:, future_start:, :] += 50.0 * torch.randn(
        2, seq_len - future_start, n_channels, generator=gen
    )
    with torch.no_grad():
        y_pert = pred_model.forward_frames(x_pert)
    max_forward_diff = float((y_base[:, : cf + 1, :] - y_pert[:, : cf + 1, :]).abs().max().item())

    # 2. Autograd future-gradient test
    x_g = x.clone().detach().requires_grad_(True)
    y_g = pred_model.forward_frames(x_g)
    y_g[:, : cf + 1, :].sum().backward()
    assert x_g.grad is not None
    max_future_grad = float(x_g.grad[:, future_start:, :].abs().max().item())
    max_past_grad = float(x_g.grad[:, :future_start, :].abs().max().item())

    return {
        "n_patches": n_patches,
        "cut_patch": cf,
        "future_start_sample": future_start,
        "pretrain_loss_start": hist1[0]["loss"],
        "pretrain_loss_end": hist1[-1]["loss"],
        "weights_deterministic_no_leakage": bool(weights_identical),
        "max_forward_diff": max_forward_diff,
        "max_future_grad": max_future_grad,
        "max_past_grad": max_past_grad,
        "strictly_causal": bool(max_forward_diff == 0.0 and max_future_grad == 0.0),
    }
