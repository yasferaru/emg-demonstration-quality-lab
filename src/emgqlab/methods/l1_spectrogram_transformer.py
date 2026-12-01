"""L1 — Strictly Causal EMG2Force Spectrogram Transformer.

Architectural alignment & provenance audit vs. workspace ForceBand reference
(`output/benchmark/forceband_continuation/source/emg2force/model.py`, `encoder.py`,
and `emg2force.ckpt`, SHA-256 `f528b3fb...`, 29,007,773 params, commit
`4e02176289acb3b70121ead16f3d1272a0b0d67d`):
  1. Released `emg2force.ckpt` is NOT loaded or used for initialization because
     its pretraining membership on ForceBand recordings is unverified. All Task
     05G weights are trained strictly from scratch inside permitted training folds.
  2. Released `SpectroDINOEncoder` uses non-causal `torch.stft(..., center=True,
     pad_mode="reflect")`, full-window standardization (`mean/std` over the entire
     time axis), non-causal ViT patch attention, and full-window `F.interpolate`.
  3. Released `BasicTransformer` runs `nn.TransformerEncoder` without a causal
     attention mask and accepts unmatched privileges (`use_prev_force=True` force
     history + 10 IMU channels alongside 8 EMG channels).

This module implements a compact, deterministic, 100% strictly causal PyTorch
Spectrogram Transformer (`CausalSpectrogramTransformer`) under matched privileges:
  - `CausalSTFTFrontEnd`: left-padded causal STFT log-magnitude spectrogram (no
    future sample padding) + optional causal RMS envelope + train-only channel/
    frequency standardization and symmetric z-clipping (informed by shift-diagnostics).
  - `CausalTransformerEncoder`: sinusoidal positional encoding + explicit upper-
    triangular causal multi-head self-attention mask blocking all `j > i` +
    pre-LN residual MLP blocks + linear prediction head.
  - `verify_l1_strict_causality`: automated future-perturbation (`max_diff == 0.0`)
    and autograd future-gradient (`max_grad == 0.0`) verification.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

FORCEBAND_REFERENCE_AUDIT: dict[str, Any] = {
    "reference_source_dir": "output/benchmark/forceband_continuation/source/emg2force",
    "reference_commit": "4e02176289acb3b70121ead16f3d1272a0b0d67d",
    "reference_checkpoint": "output/benchmark/forceband_continuation/emg2force.ckpt",
    "reference_checkpoint_sha256": "f528b3fb72ee7ea3edebb03ca77e24e7fd66d08322fb3a95601dfc947176f01a",
    "reference_checkpoint_params": 29007773,
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_deterministic_permitted_train_only",
    "removed_reference_violations": [
        "unverified_pretraining_membership_in_released_ckpt",
        "non_causal_stft_center_reflect_and_whole_window_standardization",
        "non_causal_vit_and_unmasked_transformer_self_attention",
        "teacher_forced_or_recursive_prev_force_history_and_10ch_imu_privilege",
    ],
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
    },
}


def set_deterministic_seed(seed: int = 42) -> None:
    """Set deterministic PyTorch random seeds for reproducible initialization & training."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class CausalSTFTFrontEnd(nn.Module):
    """Strictly causal log-magnitude STFT + train-only channel-frequency normalizer.

    Given input `x` of shape `(B, T, C)`:
      - `causal_align="window_end"` (default when `T` is a multiple of `hop_length`):
        left-pads by `pad_left = max(0, win_length - hop_length)` zeros so output
        frame `m` depends ONLY on original samples `<= (m + 1) * hop_length - 1`.
      - `causal_align="sample_end"`:
        left-pads by `pad_left = win_length - 1` zeros so output frame `m` depends
        ONLY on original samples `<= m * hop_length`.

    No right-hand padding, no `center=True`, and no cross-time normalization are
    ever used. Normalization statistics (`feat_mean`, `feat_std`) are fit strictly
    on training folds and applied pointwise with symmetric `[-z_clip, +z_clip]`
    clipping.
    """

    def __init__(
        self,
        n_channels: int,
        n_fft: int = 64,
        win_length: int = 64,
        hop_length: int = 50,
        n_freq_bins: int | None = 16,
        z_clip: float = 5.0,
        include_causal_rms: bool = True,
        include_raw_last: bool = False,
        causal_align: str = "window_end",
    ) -> None:
        super().__init__()
        if causal_align not in ("window_end", "sample_end"):
            raise ValueError(f"Unsupported causal_align: {causal_align}")
        if win_length < 2:
            raise ValueError("win_length must be >= 2")
        if hop_length < 1:
            raise ValueError("hop_length must be >= 1")
        if n_fft < win_length:
            raise ValueError("n_fft must be >= win_length")

        self.n_channels = int(n_channels)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.raw_freq_bins = self.n_fft // 2 + 1
        self.n_freq_bins = (
            min(int(n_freq_bins), self.raw_freq_bins)
            if n_freq_bins is not None
            else self.raw_freq_bins
        )
        self.z_clip = float(z_clip)
        self.include_causal_rms = bool(include_causal_rms)
        self.include_raw_last = bool(include_raw_last)
        self.causal_align = causal_align

        if causal_align == "window_end":
            self.pad_left = max(0, self.win_length - self.hop_length)
        else:
            self.pad_left = self.win_length - 1

        self.out_features = self.n_channels * self.n_freq_bins
        if self.include_causal_rms:
            self.out_features += self.n_channels
        if self.include_raw_last:
            self.out_features += self.n_channels

        self.register_buffer("window", torch.hann_window(self.win_length), persistent=True)
        # Precomputed exact frequency-bin averaging matrix (MPS- and CPU-safe, zero cross-time mixing)
        pool_w = torch.zeros((self.raw_freq_bins, self.n_freq_bins), dtype=torch.float32)
        for i in range(self.n_freq_bins):
            st = (i * self.raw_freq_bins) // self.n_freq_bins
            ed = math.ceil(((i + 1) * self.raw_freq_bins) / self.n_freq_bins)
            ed = max(ed, st + 1)
            pool_w[st:ed, i] = 1.0 / float(ed - st)
        self.register_buffer("freq_pool_weight", pool_w, persistent=True)
        self.register_buffer("feat_mean", torch.zeros(self.out_features), persistent=True)
        self.register_buffer("feat_std", torch.ones(self.out_features), persistent=True)
        self.register_buffer("normalizer_fitted", torch.tensor(False, dtype=torch.bool), persistent=True)

    def frame_end_sample_index(self, frame_idx: int) -> int:
        """Return the rightmost original input sample index visible to `frame_idx`."""
        if self.causal_align == "window_end":
            return (int(frame_idx) + 1) * self.hop_length - 1
        return int(frame_idx) * self.hop_length

    def extract_raw_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized strictly causal spectrogram features `(B, S, out_features)`."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (B, T, C), got shape {tuple(x.shape)}")
        B, T, C = x.shape
        if C != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {C}")

        # (B, C, T) -> causal left-only zero padding
        x_bct = x.transpose(1, 2)
        if self.pad_left > 0:
            x_pad = F.pad(x_bct, (self.pad_left, 0), mode="constant", value=0.0)
        else:
            x_pad = x_bct

        if x_pad.shape[-1] < self.win_length:
            extra = self.win_length - x_pad.shape[-1]
            x_pad = F.pad(x_pad, (extra, 0), mode="constant", value=0.0)

        # (B, C, S, win_length)
        frames = x_pad.unfold(dimension=-1, size=self.win_length, step=self.hop_length)
        S = frames.shape[2]

        win = self.window.to(device=frames.device, dtype=frames.dtype)
        windowed = frames * win
        spec = torch.fft.rfft(windowed, n=self.n_fft, dim=-1)
        # Smooth log-magnitude (sqrt(re^2 + im^2 + eps) avoids NaN grad at 0)
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-12)
        log_mag = torch.log1p(mag)  # (B, C, S, raw_freq_bins)

        if self.n_freq_bins < self.raw_freq_bins:
            # Pool strictly along the frequency axis via fixed linear matrix (zero cross-time mixing, MPS-safe)
            pw = self.freq_pool_weight.to(device=log_mag.device, dtype=log_mag.dtype)
            log_mag = torch.matmul(log_mag, pw)

        # Rearrange to (B, S, C * n_freq_bins)
        parts = [log_mag.permute(0, 2, 1, 3).reshape(B, S, C * self.n_freq_bins)]

        if self.include_causal_rms:
            rms = torch.log1p(torch.sqrt(frames.square().mean(dim=-1) + 1e-12))  # (B, C, S)
            parts.append(rms.transpose(1, 2))  # (B, S, C)

        if self.include_raw_last:
            last_val = frames[..., -1].transpose(1, 2)  # (B, S, C), causal sample at end of frame
            parts.append(last_val)

        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def fit_normalizer(self, train_sequences: Sequence[torch.Tensor] | torch.Tensor) -> "CausalSTFTFrontEnd":
        """Fit channel-frequency mean/std strictly on training sequences (`zero_val_leakage=True`)."""
        seqs = [train_sequences] if isinstance(train_sequences, torch.Tensor) else list(train_sequences)
        if not seqs:
            raise ValueError("train_sequences must be non-empty")

        feats_list = []
        for seq in seqs:
            t = seq if seq.ndim == 3 else seq.unsqueeze(0)
            f = self.extract_raw_features(t.to(dtype=torch.float32, device=self.window.device))
            feats_list.append(f.reshape(-1, self.out_features))

        all_feats = torch.cat(feats_list, dim=0)
        mean = all_feats.mean(dim=0)
        std = all_feats.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)
        self.normalizer_fitted.fill_(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_raw_features(x)
        mean = self.feat_mean.to(device=feats.device, dtype=feats.dtype)
        std = self.feat_std.to(device=feats.device, dtype=feats.dtype)
        normed = (feats - mean) / std
        if self.z_clip > 0.0:
            normed = torch.clamp(normed, -self.z_clip, self.z_clip)
        return normed


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal positional encoding supporting arbitrary causal sequence lengths."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / self.d_model)
        )
        self.register_buffer("div_term", div_term, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S = x.shape[1]
        pos = torch.arange(S, device=x.device, dtype=torch.float32).unsqueeze(1)
        pe = torch.zeros(S, self.d_model, device=x.device, dtype=torch.float32)
        div = self.div_term.to(device=x.device)
        pe[:, 0::2] = torch.sin(pos * div)
        if self.d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(pos * div)
        else:
            pe[:, 1::2] = torch.cos(pos * div[:-1])
        return x + pe.unsqueeze(0).to(dtype=x.dtype)


class CausalMultiHeadSelfAttention(nn.Module):
    """Explicit upper-triangular masked causal multi-head self-attention.

    Uses an explicit boolean mask blocking `j > i` (`-inf` before softmax) so
    exact bit-level causality (`max_diff == 0.0`) holds deterministically on both
    CPU and Apple Silicon MPS without backend-specific fast-path discrepancies.
    """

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, S, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, S, S)
        # Explicit upper-triangular causal mask blocking future positions j > i
        causal_mask = torch.triu(
            torch.ones((S, S), dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # (B, H, S, head_dim)
        out = out.transpose(1, 2).reshape(B, S, D)
        return self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    """Pre-LN causal Transformer encoder block with residual MLP."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        ff = int(d_ff) if d_ff is not None else 2 * int(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalMultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.mlp(self.norm2(x))
        return x


class CausalSpectrogramTransformer(nn.Module):
    """L1 — Compact, Strictly Causal EMG2Force Spectrogram Transformer.

    Strictly enforces:
      - `force_history=False` (no target feedback input)
      - `task_label_input=False` (no task-identity conditioning)
      - `causal_only=True` (causal STFT + explicit upper-triangular attention mask)
      - `zero_val_leakage=True` (train-only channel-frequency normalizer + z-clipping)
    """

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int | None = 128,
        dropout: float = 0.15,
        n_fft: int = 64,
        win_length: int = 64,
        hop_length: int = 50,
        n_freq_bins: int | None = 16,
        z_clip: float = 5.0,
        include_causal_rms: bool = True,
        include_raw_last: bool = False,
        causal_align: str = "window_end",
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        self.frames_per_target = int(frames_per_target)

        self.frontend = CausalSTFTFrontEnd(
            n_channels=n_channels,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_freq_bins=n_freq_bins,
            z_clip=z_clip,
            include_causal_rms=include_causal_rms,
            include_raw_last=include_raw_last,
            causal_align=causal_align,
        )
        self.input_proj = nn.Sequential(
            nn.Linear(self.frontend.out_features, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = SinusoidalPositionalEncoding(self.d_model)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(int(n_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.out_dim)

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalSpectrogramTransformer":
        """Fit spectrogram channel-frequency statistics strictly on training folds."""
        self.frontend.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def forward_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning frame-level predictions `(B, S, out_dim)`."""
        h = self.frontend(x)
        h = self.input_proj(h)
        h = self.pos_enc(h)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return self.head(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass aligned to target resolution `(B, S // frames_per_target, out_dim)`.

        When `frames_per_target > 1`, causally averages each contiguous group of
        `frames_per_target` sub-frames `[w*K : (w+1)*K]`. Because every sub-frame in
        window `w` only touches samples `<= (w+1)*T_w - 1`, window averaging is 100%
        strictly causal with respect to future windows `w' > w`.
        """
        y_frames = self.forward_frames(x)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


def verify_l1_strict_causality(
    model: CausalSpectrogramTransformer,
    seq_len: int = 1000,
    cut_frame: int | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Prove exact mathematical causality via both future-perturbation & autograd tests.

    1. Forward future-perturbation test: perturbs ALL input samples strictly after
       the rightmost sample visible to `cut_frame` and asserts `max_diff == 0.0`
       across every output frame `0 .. cut_frame`.
    2. Autograd Jacobian test: backpropagates from `y[:, cut_frame, :].sum()` and
       asserts `max_future_grad == 0.0` on all future input samples.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(2, int(seq_len), model.n_channels, generator=gen, dtype=torch.float32).to(device)

    with torch.no_grad():
        y_base = model.forward_frames(x)
    n_frames = y_base.shape[1]
    if n_frames < 3:
        raise ValueError(f"Sequence too short for causality test: n_frames={n_frames}")
    cf = (n_frames // 2) if cut_frame is None else int(cut_frame)
    last_allowed_sample = model.frontend.frame_end_sample_index(cf)
    future_start = last_allowed_sample + 1
    if future_start >= seq_len:
        raise ValueError(
            f"cut_frame={cf} leaves no future samples (last_allowed={last_allowed_sample}, seq_len={seq_len})"
        )

    # 1. Forward perturbation test
    x_pert = x.clone()
    noise = torch.randn(
        2, seq_len - future_start, model.n_channels, generator=gen, dtype=torch.float32
    ).to(device)
    x_pert[:, future_start:, :] = x_pert[:, future_start:, :] + 50.0 * noise + 25.0

    with torch.no_grad():
        y_pert = model.forward_frames(x_pert)
    max_forward_diff = float((y_base[:, : cf + 1, :] - y_pert[:, : cf + 1, :]).abs().max().item())

    # 2. Autograd gradient test
    x_grad = x.clone().detach().requires_grad_(True)
    y_grad = model.forward_frames(x_grad)
    loss = y_grad[:, : cf + 1, :].sum()
    loss.backward()
    assert x_grad.grad is not None
    max_future_grad = float(x_grad.grad[:, future_start:, :].abs().max().item())
    max_past_grad = float(x_grad.grad[:, : future_start, :].abs().max().item())

    if was_training:
        model.train()

    return {
        "n_frames": int(n_frames),
        "cut_frame": int(cf),
        "future_start_sample": int(future_start),
        "max_forward_diff": max_forward_diff,
        "max_future_grad": max_future_grad,
        "max_past_grad": max_past_grad,
        "strictly_causal": bool(max_forward_diff == 0.0 and max_future_grad == 0.0),
    }
