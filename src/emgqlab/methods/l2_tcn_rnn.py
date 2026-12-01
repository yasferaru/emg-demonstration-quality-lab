"""L2 — Strictly Causal Temporal Convolutional (TCN) & Recurrent (GRU/LSTM) Models.

Architectural alignment & provenance audit vs. workspace `emg2pose` reference
(`output/methods/source_snapshots/emg2pose_pose_modules.source`, commit
`5f6f62b1a0a08426adffe55900842e75a8adb38c`):
  1. No pre-trained `emg2pose` checkpoint is present locally in the workspace.
     All L2a (`CausalEMGTCN`) and L2b (`CausalEMGRNN`) weights are initialized
     deterministically and trained strictly from scratch inside permitted
     training folds (`external_checkpoint_used=False`).
  2. Reference `BasePoseModule` / `StatePoseModule` optionally uses non-causal
     `right_context > 0` and ground-truth `provide_initial_pos=True`. Task 05G
     strictly enforces `right_context=0`, `force_history=False`,
     `initial_pos_input=False`, `task_label_input=False`, `causal_only=True`,
     and explicit hidden-state / receptive-field resets at trial boundaries.

Implemented architectures:
  - **L2a — `CausalEMGTCN`**: Optional strictly causal strided convolutional stem
    (mirroring `emg2pose` raw-EMG downsampling with zero right lookahead) +
    left-padded exponentially dilated 1D causal residual blocks + per-timestep
    channel LayerNorm/GroupNorm (never pooling across time!) + GELU/SiLU.
  - **L2b — `CausalEMGRNN`**: Optional strictly causal strided stem + unidirectional
    (`bidirectional=False`) multi-layer GRU or LSTM + residual skip projection +
    explicit trial-boundary hidden-state resets (`trial_ids`).
  - **`verify_l2_strict_causality`**: automated forward future-perturbation
    (`max_diff == 0.0`) and autograd future-gradient (`max_grad == 0.0`) checks.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

EMG2POSE_REFERENCE_AUDIT: dict[str, Any] = {
    "reference_source_file": "output/methods/source_snapshots/emg2pose_pose_modules.source",
    "reference_commit": "5f6f62b1a0a08426adffe55900842e75a8adb38c",
    "local_pretrained_checkpoint_found": False,
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_deterministic_permitted_train_only",
    "removed_reference_privileges": [
        "non_causal_right_context_lookahead",
        "ground_truth_initial_pose_anchoring",
    ],
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
        "right_context": 0,
    },
}


class TrainOnlySequenceNormalizer(nn.Module):
    """Per-channel train-only standardization + symmetric z-clipping (strictly causal)."""

    def __init__(self, n_channels: int, z_clip: float = 5.0) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.z_clip = float(z_clip)
        self.register_buffer("feat_mean", torch.zeros(self.n_channels), persistent=True)
        self.register_buffer("feat_std", torch.ones(self.n_channels), persistent=True)
        self.register_buffer("normalizer_fitted", torch.tensor(False, dtype=torch.bool), persistent=True)

    @torch.no_grad()
    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "TrainOnlySequenceNormalizer":
        seqs = [train_sequences] if isinstance(train_sequences, torch.Tensor) else list(train_sequences)
        if not seqs:
            raise ValueError("train_sequences must be non-empty")
        parts = []
        for s in seqs:
            t = s if s.ndim == 3 else s.unsqueeze(0)
            parts.append(t.to(dtype=torch.float32, device=self.feat_mean.device).reshape(-1, self.n_channels))
        cat = torch.cat(parts, dim=0)
        mean = cat.mean(dim=0)
        std = cat.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)
        self.normalizer_fitted.fill_(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = self.feat_mean.to(device=x.device, dtype=x.dtype)
        std = self.feat_std.to(device=x.device, dtype=x.dtype)
        out = (x - mean) / std
        if self.z_clip > 0.0:
            out = torch.clamp(out, -self.z_clip, self.z_clip)
        return out


class CausalChannelLayerNorm(nn.Module):
    """LayerNorm applied over channels independently at each timestep (100% causal).

    Unlike `nn.GroupNorm` over `(B, C, T)` (which aggregates across the time axis
    and leaks future timesteps), normalizing strictly along `C` at each `t` has
    zero cross-time mixing.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(int(num_channels), eps=eps)

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        return self.ln(x_bct.transpose(1, 2)).transpose(1, 2)


class CausalGroupNorm1d(nn.Module):
    """Per-timestep channel GroupNorm over `(B, C, T)` with zero cross-time pooling."""

    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        if num_channels % num_groups != 0:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.num_channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, self.num_channels, 1))

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        B, C, T = x_bct.shape
        g = self.num_groups
        xg = x_bct.reshape(B, g, C // g, T)
        mean = xg.mean(dim=2, keepdim=True)
        var = xg.var(dim=2, unbiased=False, keepdim=True)
        xn = (xg - mean) / torch.sqrt(var + self.eps)
        return xn.reshape(B, C, T) * self.weight + self.bias


class CausalConv1d(nn.Module):
    """Strictly causal 1D (dilated/strided) convolution via explicit left-only padding.

    - For `stride == 1`: left-pads by `(kernel_size - 1) * dilation` zeros (zero
      right padding), producing exact output length `T` where output `t` depends
      only on inputs `<= t`.
    - For `stride > 1`: left-pads by `max(0, (kernel_size - 1) * dilation - (stride - 1))`
      zeros so output `m` depends only on inputs `<= (m + 1) * stride - 1`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.dilation = int(dilation)
        eff_k = (self.kernel_size - 1) * self.dilation + 1
        if self.stride == 1:
            self.pad_left = eff_k - 1
        else:
            self.pad_left = max(0, eff_k - self.stride)
        self.conv = nn.Conv1d(
            in_channels=int(in_channels),
            out_channels=int(out_channels),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
            bias=bias,
        )

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0:
            x_bct = F.pad(x_bct, (self.pad_left, 0), mode="constant", value=0.0)
        return self.conv(x_bct)


class CausalStridedConvStem(nn.Module):
    """Strictly causal downsampling stem for raw high-rate EMG waveforms.

    Applies train-only channel normalization + optional rectified envelope branch
    `[x_norm, |x_norm|]` followed by causal strided 1D conv blocks. Output frame `m`
    depends ONLY on input samples `<= (m + 1) * total_stride - 1`.
    """

    def __init__(
        self,
        n_channels: int,
        out_channels: int,
        downsample_strides: Sequence[int] = (),
        z_clip: float = 5.0,
        append_rectified: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_channels = int(out_channels)
        self.downsample_strides = tuple(int(s) for s in downsample_strides)
        self.append_rectified = bool(append_rectified)
        self.normalizer = TrainOnlySequenceNormalizer(n_channels=n_channels, z_clip=z_clip)

        in_c = self.n_channels * (2 if self.append_rectified else 1)
        layers: list[nn.Module] = []
        total_stride = 1
        if not self.downsample_strides:
            layers.append(nn.Conv1d(in_c, self.out_channels, kernel_size=1))
            layers.append(CausalChannelLayerNorm(self.out_channels))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        else:
            cur_c = in_c
            for idx, st in enumerate(self.downsample_strides):
                if st < 1:
                    raise ValueError(f"Stride must be >= 1, got {st}")
                k = max(3, 2 * st + 1)
                mid_c = self.out_channels if idx == len(self.downsample_strides) - 1 else max(32, self.out_channels)
                layers.append(CausalConv1d(cur_c, mid_c, kernel_size=k, stride=st, dilation=1))
                layers.append(CausalChannelLayerNorm(mid_c))
                layers.append(nn.GELU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                cur_c = mid_c
                total_stride *= st

        self.total_stride = int(total_stride)
        self.net = nn.Sequential(*layers)

    def frame_end_sample_index(self, frame_idx: int) -> int:
        return (int(frame_idx) + 1) * self.total_stride - 1

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalStridedConvStem":
        self.normalizer.fit_normalizer(train_sequences)
        return self

    def forward(self, x_btc: torch.Tensor) -> torch.Tensor:
        """Transform `(B, T, C)` -> `(B, out_channels, T // total_stride)` strictly causally."""
        xn = self.normalizer(x_btc)
        if self.append_rectified:
            xn = torch.cat([xn, xn.abs()], dim=-1)
        return self.net(xn.transpose(1, 2))


def _make_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class CausalTCNBlock(nn.Module):
    """Residual dilated causal 1D convolutional block with per-timestep normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.15,
        norm_type: str = "layernorm",
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.norm1 = self._build_norm(norm_type, out_channels)
        self.act1 = _make_activation(activation)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size=kernel_size, dilation=dilation)
        self.norm2 = self._build_norm(norm_type, out_channels)
        self.act2 = _make_activation(activation)
        self.drop2 = nn.Dropout(dropout)

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    @staticmethod
    def _build_norm(norm_type: str, channels: int) -> nn.Module:
        if norm_type == "layernorm":
            return CausalChannelLayerNorm(channels)
        if norm_type == "groupnorm":
            groups = 4 if channels % 4 == 0 else (2 if channels % 2 == 0 else 1)
            return CausalGroupNorm1d(groups, channels)
        raise ValueError(f"Unsupported norm_type: {norm_type}")

    def forward(self, x_bct: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.norm1(self.conv1(x_bct))))
        h = self.drop2(self.act2(self.norm2(self.conv2(h))))
        return h + self.skip(x_bct)


def _split_contiguous_trials(trial_ids: Sequence[Any]) -> list[tuple[int, int]]:
    """Return contiguous `[start, end)` index spans for trial-boundary resets."""
    n = len(trial_ids)
    if n == 0:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if trial_ids[i] != trial_ids[i - 1]:
            spans.append((start, i))
            start = i
    spans.append((start, n))
    return spans


class CausalEMGTCN(nn.Module):
    """L2a — Strictly Causal Dilated Temporal Convolutional Network."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        hidden_channels: int = 64,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8),
        dropout: float = 0.15,
        norm_type: str = "layernorm",
        activation: str = "gelu",
        downsample_strides: Sequence[int] = (),
        append_rectified: bool = True,
        z_clip: float = 5.0,
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.hidden_channels = int(hidden_channels)
        self.frames_per_target = int(frames_per_target)

        self.stem = CausalStridedConvStem(
            n_channels=n_channels,
            out_channels=hidden_channels,
            downsample_strides=downsample_strides,
            z_clip=z_clip,
            append_rectified=append_rectified,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                CausalTCNBlock(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=int(d),
                    dropout=dropout,
                    norm_type=norm_type,
                    activation=activation,
                )
                for d in dilations
            ]
        )
        self.final_norm = CausalChannelLayerNorm(hidden_channels)
        self.head = nn.Linear(hidden_channels, out_dim)

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalEMGTCN":
        self.stem.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def frame_end_sample_index(self, frame_idx: int) -> int:
        return self.stem.frame_end_sample_index(frame_idx)

    def _forward_single_segment(self, x_btc: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_btc)  # (B, C_h, S)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        return self.head(h.transpose(1, 2))  # (B, S, out_dim)

    def forward_frames(
        self, x: torch.Tensor, trial_ids: Sequence[Any] | None = None
    ) -> torch.Tensor:
        """Forward pass returning frame-level predictions `(B, S, out_dim)` with optional trial resets."""
        if trial_ids is None:
            return self._forward_single_segment(x)
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError("trial_ids boundary splitting requires shape (1, T, C)")
        if len(trial_ids) != x.shape[1]:
            raise ValueError("len(trial_ids) must match x.shape[1]")
        outs = [self._forward_single_segment(x[:, s:e, :]) for s, e in _split_contiguous_trials(trial_ids)]
        return torch.cat(outs, dim=1)

    def forward(
        self, x: torch.Tensor, trial_ids: Sequence[Any] | None = None
    ) -> torch.Tensor:
        y_frames = self.forward_frames(x, trial_ids=trial_ids)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


class CausalEMGRNN(nn.Module):
    """L2b — Strictly Causal Unidirectional Multi-Layer GRU/LSTM with Trial Resets."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        rnn_type: str = "gru",
        dropout: float = 0.15,
        downsample_strides: Sequence[int] = (),
        append_rectified: bool = True,
        z_clip: float = 5.0,
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        if rnn_type not in ("gru", "lstm"):
            raise ValueError(f"rnn_type must be 'gru' or 'lstm', got {rnn_type}")
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.rnn_type = rnn_type
        self.frames_per_target = int(frames_per_target)

        self.stem = CausalStridedConvStem(
            n_channels=n_channels,
            out_channels=hidden_size,
            downsample_strides=downsample_strides,
            z_clip=z_clip,
            append_rectified=append_rectified,
            dropout=dropout,
        )
        rnn_cls = nn.GRU if rnn_type == "gru" else nn.LSTM
        # Strictly unidirectional (bidirectional=False)
        self.rnn = rnn_cls(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.res_proj = nn.Linear(hidden_size, hidden_size)
        self.final_norm = nn.LayerNorm(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, out_dim)

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalEMGRNN":
        self.stem.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def frame_end_sample_index(self, frame_idx: int) -> int:
        return self.stem.frame_end_sample_index(frame_idx)

    def _forward_single_segment(
        self, x_btc: torch.Tensor, hx: Any = None
    ) -> tuple[torch.Tensor, Any]:
        h_in = self.stem(x_btc).transpose(1, 2)  # (B, S, hidden_size)
        rnn_out, h_next = self.rnn(h_in, hx)
        h = self.final_norm(self.drop(rnn_out) + self.res_proj(h_in))
        return self.head(h), h_next

    def forward_frames(
        self,
        x: torch.Tensor,
        hx: Any = None,
        trial_ids: Sequence[Any] | None = None,
    ) -> torch.Tensor:
        """Forward pass returning `(B, S, out_dim)` with explicit trial-boundary hidden resets."""
        if trial_ids is None:
            out, _ = self._forward_single_segment(x, hx=hx)
            return out
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError("trial_ids boundary reset requires shape (1, T, C)")
        if len(trial_ids) != x.shape[1]:
            raise ValueError("len(trial_ids) must match x.shape[1]")
        outs = []
        for s, e in _split_contiguous_trials(trial_ids):
            # Explicit hidden-state reset (hx=None) at every trial boundary
            seg_out, _ = self._forward_single_segment(x[:, s:e, :], hx=None)
            outs.append(seg_out)
        return torch.cat(outs, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        hx: Any = None,
        trial_ids: Sequence[Any] | None = None,
    ) -> torch.Tensor:
        y_frames = self.forward_frames(x, hx=hx, trial_ids=trial_ids)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


def verify_l2_strict_causality(
    model: CausalEMGTCN | CausalEMGRNN,
    seq_len: int = 250,
    cut_frame: int | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Prove exact mathematical causality (`max_diff == 0.0` & `max_grad == 0.0`) for L2a/L2b."""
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
    last_allowed_sample = model.frame_end_sample_index(cf)
    future_start = last_allowed_sample + 1
    if future_start >= seq_len:
        raise ValueError(
            f"cut_frame={cf} leaves no future samples (last_allowed={last_allowed_sample}, seq_len={seq_len})"
        )

    # 1. Forward future-perturbation invariance
    x_pert = x.clone()
    noise = torch.randn(
        2, seq_len - future_start, model.n_channels, generator=gen, dtype=torch.float32
    ).to(device)
    x_pert[:, future_start:, :] = x_pert[:, future_start:, :] + 50.0 * noise + 25.0
    with torch.no_grad():
        y_pert = model.forward_frames(x_pert)
    max_forward_diff = float((y_base[:, : cf + 1, :] - y_pert[:, : cf + 1, :]).abs().max().item())

    # 2. Autograd future-gradient invariance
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
        "model_class": model.__class__.__name__,
        "n_frames": int(n_frames),
        "cut_frame": int(cf),
        "future_start_sample": int(future_start),
        "max_forward_diff": max_forward_diff,
        "max_future_grad": max_future_grad,
        "max_past_grad": max_past_grad,
        "strictly_causal": bool(max_forward_diff == 0.0 and max_future_grad == 0.0),
    }


def verify_trial_boundary_reset(
    model: CausalEMGTCN | CausalEMGRNN,
    seg_len: int = 32,
    seed: int = 77,
) -> dict[str, Any]:
    """Verify trial-boundary resets prevent hidden-state or conv bleed from trial 0 into trial 1."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(1, 2 * int(seg_len), model.n_channels, generator=gen, dtype=torch.float32).to(device)
    tids = [0] * int(seg_len) + [1] * int(seg_len)

    x_pert = x.clone()
    x_pert[:, : int(seg_len), :] = x_pert[:, : int(seg_len), :] + 100.0

    with torch.no_grad():
        y0 = model.forward_frames(x, trial_ids=tids)
        y1 = model.forward_frames(x_pert, trial_ids=tids)

    half_frames = y0.shape[1] // 2
    max_trial1_diff = float((y0[:, half_frames:, :] - y1[:, half_frames:, :]).abs().max().item())
    if was_training:
        model.train()
    return {
        "model_class": model.__class__.__name__,
        "max_trial1_diff": max_trial1_diff,
        "boundary_reset_exact": bool(max_trial1_diff == 0.0),
    }
