"""L3 — Strictly Causal EMGFormer Residual Multimodal / Vision Fusion.

Architectural alignment & access-blocker provenance audit vs. workspace EgoEMG
reference (`output/methods/source_snapshots/egoemg_readme.source`, commit
`6b6e4172b7141d78eda9983a919e6dcbf3a754df`):
  1. Raw EgoEMG and Kaiwu Kitchen datasets/checkpoints remain externally blocked
     (`BLOCKED_EXTERNAL` per Task 05A/05B). No external acquisition or access
     bypass is attempted; all Task 05H models are trained strictly from scratch
     on accessible multimodal datasets verified in Task 05B (`ForceBand` RGB +
     EMG, `putEMG` 576p RGB + EMG, `NinaPro DB5/DB2` CyberGlove + IMU + EMG, and
     `EMG-1 8ch-mocap` MCAP + IMU + EMG with explicit estimated-pose labeling).
  2. Captures the EgoEMG residual fusion paradigm (`EMGFormer` primary EMG
     encoder + auxiliary visual/kinematic encoder + gated cross-modal residual
     `h_fused = h_emg + gate * ResidualCrossModal(h_emg, h_aux)`) under strict
     temporal causality (`j > i` masked in both self- and cross-attention) and
     graceful missing-modality fallback (modality dropout during training + exact
     zero-gate EMG-only fallback when auxiliary streams are absent, masked, or
     contain non-finite corruption).
"""

from __future__ import annotations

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

from l1_spectrogram_transformer import (
    CausalSTFTFrontEnd,
    CausalTransformerBlock,
    SinusoidalPositionalEncoding,
    set_deterministic_seed,
)
from l2_tcn_rnn import CausalChannelLayerNorm, CausalConv1d, TrainOnlySequenceNormalizer

EGOEMG_REFERENCE_AUDIT: dict[str, Any] = {
    "reference_source_file": "output/methods/source_snapshots/egoemg_readme.source",
    "reference_commit": "6b6e4172b7141d78eda9983a919e6dcbf3a754df",
    "raw_egoemg_access_status": "BLOCKED_EXTERNAL",
    "raw_kaiwu_access_status": "BLOCKED_EXTERNAL",
    "external_acquisition_attempted": False,
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_deterministic_permitted_train_only",
    "evaluated_accessible_multimodal_datasets": [
        "ForceBand (8ch 1000Hz EMG + 30Hz RGB video -> 5-finger force)",
        "putEMG (24ch 5120Hz EMG + 576p 30Hz RGB video -> 10-ch force)",
        "NinaPro DB5 (16ch 200Hz EMG + 22ch CyberGlove + 3ch IMU -> 12-class gestures)",
        "NinaPro DB2 (12ch 2000Hz EMG + 22ch CyberGlove + 36ch IMU -> 17-class gestures)",
        "EMG-1 8ch-mocap (8ch 2000Hz EMG + 6ch IMU + MCAP video timestamps -> estimated pose supplement; tagged non-ground-truth)",
    ],
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
    },
}


class CausalAuxiliaryEncoder(nn.Module):
    """Strictly causal encoder for auxiliary vision / kinematic / IMU streams.

    Sanitizes non-finite entries before normalization (preventing NaN leakage),
    applies train-only standardization + z-clipping, and encodes with a strictly
    causal left-padded 1D convolution + pointwise residual MLP.
    """

    def __init__(
        self,
        aux_dim: int,
        d_model: int = 48,
        kernel_size: int = 3,
        dropout: float = 0.15,
        z_clip: float = 5.0,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.d_model = int(d_model)
        self.normalizer = TrainOnlySequenceNormalizer(n_channels=self.aux_dim, z_clip=z_clip)
        self.in_proj = nn.Sequential(
            nn.Linear(self.aux_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.causal_conv = CausalConv1d(
            in_channels=self.d_model,
            out_channels=self.d_model,
            kernel_size=kernel_size,
            stride=1,
            dilation=1,
        )
        self.norm = CausalChannelLayerNorm(self.d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    @torch.no_grad()
    def fit_normalizer(
        self, train_aux_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalAuxiliaryEncoder":
        seqs = (
            [train_aux_sequences]
            if isinstance(train_aux_sequences, torch.Tensor)
            else list(train_aux_sequences)
        )
        clean_parts = []
        for s in seqs:
            t = s if s.ndim == 3 else s.unsqueeze(0)
            flat = t.to(dtype=torch.float32, device=self.normalizer.feat_mean.device).reshape(
                -1, self.aux_dim
            )
            finite_rows = torch.isfinite(flat).all(dim=-1)
            if finite_rows.any():
                clean_parts.append(flat[finite_rows])
        if clean_parts:
            self.normalizer.fit_normalizer(torch.cat(clean_parts, dim=0).unsqueeze(0))
        return self

    def forward(
        self, x_aux: torch.Tensor, aux_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, S, aux_dim)` -> `(h_aux: (B, S, d_model), eff_mask: (B, S))`."""
        B, S, _ = x_aux.shape
        finite_mask = torch.isfinite(x_aux).all(dim=-1)  # (B, S)
        if aux_mask is None:
            eff_mask = finite_mask
        else:
            eff_mask = finite_mask & aux_mask.to(device=x_aux.device, dtype=torch.bool)

        safe_x = torch.where(
            eff_mask.unsqueeze(-1),
            torch.nan_to_num(x_aux, nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(x_aux),
        )
        xn = self.normalizer(safe_x)
        # Zero masked timesteps strictly before causal conv so masked slots carry zero impulse
        xn = xn * eff_mask.to(dtype=xn.dtype).unsqueeze(-1)
        h = self.in_proj(xn)
        h_conv = self.drop(self.act(self.norm(self.causal_conv(h.transpose(1, 2))))).transpose(1, 2)
        h_out = (h + h_conv) * eff_mask.to(dtype=h.dtype).unsqueeze(-1)
        return h_out, eff_mask


class CausalGatedResidualFusion(nn.Module):
    """Strictly causal cross-modal attention + input-dependent gated residual fusion.

    Computes:
      `h_cross = CausalCrossAttention(Q=h_emg, K=h_aux, V=h_aux, mask=(j > i | ~aux_mask[j]))`
      `gate = sigmoid(W_g([h_emg, h_cross])) * aux_mask`
      `h_fused = h_emg + gate * MLP(h_cross)`

    When `aux_mask` is False at timestep `i`, `gate[:, i, :] == 0.0` identically,
    producing exact EMG-only fallback `h_fused[:, i, :] == h_emg[:, i, :]`.
    """

    def __init__(self, d_model: int = 48, n_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_q = nn.LayerNorm(self.d_model)
        self.norm_kv = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Input-dependent residual gate initialized slightly conservative (bias = -0.5)
        self.gate_proj = nn.Linear(2 * self.d_model, self.d_model)
        nn.init.constant_(self.gate_proj.bias, -0.5)

        self.res_mlp = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
        )

    def forward(
        self, h_emg: torch.Tensor, h_aux: torch.Tensor, aux_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, D = h_emg.shape
        q = self.q_proj(self.norm_q(h_emg)).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        kv_in = self.norm_kv(h_aux)
        k = self.k_proj(kv_in).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, S, S)
        # Strictly causal mask (j > i blocked) combined with auxiliary validity mask
        causal_block = torch.triu(
            torch.ones((S, S), dtype=torch.bool, device=h_emg.device), diagonal=1
        )  # (S, S)
        key_invalid = ~aux_mask.to(device=h_emg.device, dtype=torch.bool)  # (B, S)
        full_block = causal_block.unsqueeze(0) | key_invalid.unsqueeze(1)  # (B, S, S)

        # Safe softmax when an entire row is blocked (e.g. all past aux frames missing)
        all_blocked = full_block.all(dim=-1, keepdim=True)  # (B, S, 1)
        safe_scores = scores.masked_fill(full_block.unsqueeze(1), float("-inf"))
        safe_scores = torch.where(all_blocked.unsqueeze(1), torch.zeros_like(safe_scores), safe_scores)
        attn = F.softmax(safe_scores, dim=-1)
        attn = torch.where(all_blocked.unsqueeze(1), torch.zeros_like(attn), attn)
        attn = self.attn_drop(attn)

        cross = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        cross = self.out_proj(cross)

        # Gate strictly zeroed wherever auxiliary modality is unavailable at time i
        gate_mask = aux_mask.to(device=h_emg.device, dtype=h_emg.dtype).unsqueeze(-1)  # (B, S, 1)
        gate = torch.sigmoid(self.gate_proj(torch.cat([h_emg, cross], dim=-1))) * gate_mask
        h_fused = h_emg + gate * self.res_mlp(cross)
        return h_fused, gate


class CausalEMGFormerFusion(nn.Module):
    """L3 — Causal EMGFormer Residual Multimodal / Vision Fusion Architecture.

    Supports:
      - Primary EMG branch via strictly causal STFT (`use_stft=True`) or direct
        conditioned sequence projection (`use_stft=False`).
      - Optional auxiliary vision / kinematic / IMU stream fused via strictly
        causal gated cross-modal residual attention.
      - Modality dropout during training (`modality_dropout_p`) and deterministic
        zero-gate fallback to the primary EMG branch when `x_aux is None` or
        `aux_mask` is False.
    """

    def __init__(
        self,
        emg_channels: int,
        aux_dim: int,
        out_dim: int,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        dropout: float = 0.15,
        modality_dropout_p: float = 0.25,
        aux_noise_aug_p: float = 0.15,
        use_stft: bool = True,
        n_fft: int = 128,
        win_length: int = 128,
        hop_length: int = 125,
        n_freq_bins: int | None = 16,
        causal_align: str = "window_end",
        z_clip: float = 5.0,
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        self.emg_channels = int(emg_channels)
        self.aux_dim = int(aux_dim)
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        self.use_stft = bool(use_stft)
        self.modality_dropout_p = float(modality_dropout_p)
        self.aux_noise_aug_p = float(aux_noise_aug_p)
        self.frames_per_target = int(frames_per_target)

        if self.use_stft:
            self.emg_frontend: nn.Module = CausalSTFTFrontEnd(
                n_channels=self.emg_channels,
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                n_freq_bins=n_freq_bins,
                z_clip=z_clip,
                include_causal_rms=True,
                include_raw_last=False,
                causal_align=causal_align,
            )
            emg_feat_dim = self.emg_frontend.out_features
        else:
            self.emg_frontend = TrainOnlySequenceNormalizer(
                n_channels=self.emg_channels, z_clip=z_clip
            )
            emg_feat_dim = self.emg_channels

        self.emg_in_proj = nn.Sequential(
            nn.Linear(emg_feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = SinusoidalPositionalEncoding(self.d_model)
        self.emg_blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=self.d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout
                )
                for _ in range(int(n_layers))
            ]
        )
        self.emg_norm = nn.LayerNorm(self.d_model)

        self.aux_encoder = CausalAuxiliaryEncoder(
            aux_dim=self.aux_dim, d_model=self.d_model, kernel_size=3, dropout=dropout, z_clip=z_clip
        )
        self.fusion = CausalGatedResidualFusion(
            d_model=self.d_model, n_heads=n_heads, dropout=dropout
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.out_dim)

    def frame_end_sample_index(self, frame_idx: int) -> int:
        if self.use_stft:
            return self.emg_frontend.frame_end_sample_index(frame_idx)
        return int(frame_idx)

    @torch.no_grad()
    def fit_normalizers(
        self,
        train_emg_sequences: Sequence[torch.Tensor] | torch.Tensor,
        train_aux_sequences: Sequence[torch.Tensor] | torch.Tensor | None = None,
    ) -> "CausalEMGFormerFusion":
        """Fit EMG and auxiliary normalizers strictly on training folds (`zero_val_leakage=True`)."""
        self.emg_frontend.fit_normalizer(train_emg_sequences)
        if train_aux_sequences is not None:
            self.aux_encoder.fit_normalizer(train_aux_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def encode_emg(self, x_emg: torch.Tensor) -> torch.Tensor:
        h = self.emg_frontend(x_emg)
        h = self.emg_in_proj(h)
        h = self.pos_enc(h)
        for blk in self.emg_blocks:
            h = blk(h)
        return self.emg_norm(h)

    @staticmethod
    def _align_aux_causally(
        x_aux: torch.Tensor, target_len: int, aux_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Align auxiliary frames `(B, S_aux, C_aux)` to EMG frame count `S` causally (zero-order hold)."""
        B, S_aux, C_aux = x_aux.shape
        if S_aux == target_len:
            return x_aux, aux_mask
        if target_len % S_aux == 0:
            rep = target_len // S_aux
            # Causal repeat of each frame across its sub-frames (never looks ahead to next aux frame)
            xa = x_aux.repeat_interleave(rep, dim=1)
            am = aux_mask.repeat_interleave(rep, dim=1) if aux_mask is not None else None
            return xa, am
        # General causal floor-index mapping: idx[t] = floor(t * S_aux / target_len)
        idx = torch.floor(
            torch.arange(target_len, device=x_aux.device, dtype=torch.float32)
            * (float(S_aux) / float(target_len))
        ).long().clamp(0, S_aux - 1)
        xa = x_aux[:, idx, :]
        am = aux_mask[:, idx] if aux_mask is not None else None
        return xa, am

    def forward_frames(
        self,
        x_emg: torch.Tensor,
        x_aux: torch.Tensor | None = None,
        aux_mask: torch.Tensor | None = None,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h_emg = self.encode_emg(x_emg)  # (B, S, D)
        B, S, D = h_emg.shape

        if x_aux is None:
            h_fused = h_emg
            gate = torch.zeros((B, S, D), device=h_emg.device, dtype=h_emg.dtype)
        else:
            xa, am = self._align_aux_causally(x_aux, S, aux_mask)
            if self.training and self.modality_dropout_p > 0.0:
                # Sequence-level modality dropout so EMG branch stays strong when vision drops
                keep_seq = (
                    torch.rand((B, 1), device=h_emg.device) >= self.modality_dropout_p
                ).expand(B, S)
                am = keep_seq if am is None else (am.to(device=h_emg.device, dtype=torch.bool) & keep_seq)
            if self.training and self.aux_noise_aug_p > 0.0:
                noisy_seq = (torch.rand((B, 1, 1), device=h_emg.device) < self.aux_noise_aug_p).to(
                    dtype=xa.dtype
                )
                xa = xa + noisy_seq * (2.0 * torch.randn_like(xa))

            h_aux, eff_mask = self.aux_encoder(xa, aux_mask=am)
            if not eff_mask.any():
                # Exact deterministic EMG-only fallback when auxiliary stream is completely absent
                h_fused = h_emg
                gate = torch.zeros((B, S, D), device=h_emg.device, dtype=h_emg.dtype)
            else:
                h_fused, gate = self.fusion(h_emg, h_aux, eff_mask)

        out = self.head(self.final_norm(h_fused))
        if return_gate:
            return out, gate
        return out

    def forward(
        self,
        x_emg: torch.Tensor,
        x_aux: torch.Tensor | None = None,
        aux_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y_frames = self.forward_frames(x_emg, x_aux=x_aux, aux_mask=aux_mask, return_gate=False)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


def verify_l3_causality_and_modality_fallback(
    model: CausalEMGFormerFusion,
    emg_seq_len: int = 1000,
    cut_frame: int | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify exact temporal causality (EMG + auxiliary) and clean missing-modality fallback."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x_emg = torch.randn(2, int(emg_seq_len), model.emg_channels, generator=gen).to(device)

    with torch.no_grad():
        y_emg_only = model.forward_frames(x_emg, x_aux=None)
    n_frames = int(y_emg_only.shape[1])
    x_aux = torch.randn(2, n_frames, model.aux_dim, generator=gen).to(device)
    cf = (n_frames // 2) if cut_frame is None else int(cut_frame)

    with torch.no_grad():
        y_base = model.forward_frames(x_emg, x_aux=x_aux)

    # 1. Future EMG perturbation + autograd gradient check
    future_emg_start = model.frame_end_sample_index(cf) + 1
    x_emg_pert = x_emg.clone()
    x_emg_pert[:, future_emg_start:, :] += 50.0 * torch.randn(
        2, emg_seq_len - future_emg_start, model.emg_channels, generator=gen
    ).to(device)
    with torch.no_grad():
        y_emg_pert = model.forward_frames(x_emg_pert, x_aux=x_aux)
    max_emg_future_diff = float((y_base[:, : cf + 1, :] - y_emg_pert[:, : cf + 1, :]).abs().max().item())

    # 2. Future auxiliary perturbation check
    x_aux_pert = x_aux.clone()
    x_aux_pert[:, cf + 1 :, :] += 50.0 * torch.randn(
        2, n_frames - (cf + 1), model.aux_dim, generator=gen
    ).to(device)
    with torch.no_grad():
        y_aux_pert = model.forward_frames(x_emg, x_aux=x_aux_pert)
    max_aux_future_diff = float((y_base[:, : cf + 1, :] - y_aux_pert[:, : cf + 1, :]).abs().max().item())

    # 3. Autograd future gradient check (both EMG and auxiliary)
    xe_g = x_emg.clone().detach().requires_grad_(True)
    xa_g = x_aux.clone().detach().requires_grad_(True)
    yg = model.forward_frames(xe_g, x_aux=xa_g)
    yg[:, : cf + 1, :].sum().backward()
    assert xe_g.grad is not None and xa_g.grad is not None
    max_emg_future_grad = float(xe_g.grad[:, future_emg_start:, :].abs().max().item())
    max_aux_future_grad = float(xa_g.grad[:, cf + 1 :, :].abs().max().item())
    max_emg_past_grad = float(xe_g.grad[:, :future_emg_start, :].abs().max().item())

    # 4. Missing-modality / NaN-corrupted auxiliary fallback check
    x_aux_nan = torch.full_like(x_aux, float("nan"))
    zero_mask = torch.zeros((2, n_frames), dtype=torch.bool, device=device)
    with torch.no_grad():
        y_masked = model.forward_frames(x_emg, x_aux=x_aux_pert, aux_mask=zero_mask)
        y_nan_aux = model.forward_frames(x_emg, x_aux=x_aux_nan)
    max_fallback_masked_diff = float((y_emg_only - y_masked).abs().max().item())
    max_fallback_nan_diff = float((y_emg_only - y_nan_aux).abs().max().item())
    all_finite = bool(
        torch.isfinite(y_emg_only).all()
        and torch.isfinite(y_masked).all()
        and torch.isfinite(y_nan_aux).all()
    )

    if was_training:
        model.train()

    return {
        "n_frames": n_frames,
        "cut_frame": cf,
        "future_emg_start": future_emg_start,
        "max_emg_future_diff": max_emg_future_diff,
        "max_aux_future_diff": max_aux_future_diff,
        "max_emg_future_grad": max_emg_future_grad,
        "max_aux_future_grad": max_aux_future_grad,
        "max_emg_past_grad": max_emg_past_grad,
        "max_fallback_masked_diff": max_fallback_masked_diff,
        "max_fallback_nan_diff": max_fallback_nan_diff,
        "all_finite": all_finite,
        "strictly_causal": bool(
            max_emg_future_diff == 0.0
            and max_aux_future_diff == 0.0
            and max_emg_future_grad == 0.0
            and max_aux_future_grad == 0.0
        ),
        "clean_modality_fallback": bool(
            all_finite and max_fallback_masked_diff == 0.0 and max_fallback_nan_diff == 0.0
        ),
    }
