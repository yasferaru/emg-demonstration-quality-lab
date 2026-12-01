"""L5 — Causal Neuromotor Population Backbone & Few-Shot Subject Personalization.

Architectural alignment & provenance audit vs. Meta Generic Neuromotor Interface
reference (`output/methods/source_snapshots/generic_readme.source`, commit
`4fdef8fa6b9f95528ff600c4c55943ae481fa2a4`, Nature 2025, CC BY-NC 4.0):
  1. No external pre-trained checkpoints are loaded (`external_checkpoint_used=False`).
     All Task 05I L5 population weights are trained deterministically from scratch
     on permitted multi-subject/multi-recording splits.
  2. Implements the Meta neuromotor population-pretraining + lightweight user
     adaptation paradigm under strict temporal causality (`j > i` masked):
     - `CausalPopulationBackbone`: strictly causal STFT/sequence front-end +
       left-padded causal conv + Pre-LN causal Transformer encoder.
     - `SubjectPersonalizationAdapter`: lightweight per-subject input affine gain/
       offset + hidden-state FiLM modulation `(1 + gamma_s) * h + beta_s` +
       LoRA-style low-rank readout residual `B @ A` initialized to exact identity/
       zero so `K = 0` zero-shot inference matches the pure population backbone
       bit-for-bit.
     - `adapt_to_subject`: freezes 100% of population backbone weights, asserts
       disjoint calibration vs. evaluation trial IDs (`zero_val_leakage=True`),
       and adapts only the lightweight adapter parameters on `K` calibration trials.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

TASK_05I_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_05I_DIR.parents[1]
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

META_NEUROMOTOR_REFERENCE_AUDIT: dict[str, Any] = {
    "reference_source_file": "output/methods/source_snapshots/generic_readme.source",
    "reference_commit": "4fdef8fa6b9f95528ff600c4c55943ae481fa2a4",
    "reference_license": "CC BY-NC 4.0",
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_deterministic_permitted_train_only",
    "population_scale_caveat": (
        "Bounded permitted splits (8 HySER subjects, 2 Meta wrist users, 1 NinaPro DB5 subject) "
        "evaluate genuine zero-shot vs. few-shot personalization mechanics without claiming "
        "to reproduce Meta's 100-user / 60-hour population corpus scale."
    ),
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
        "strict_calibration_eval_disjointness": True,
    },
}


class SubjectPersonalizationAdapter(nn.Module):
    """Lightweight identity-initialized per-subject FiLM + LoRA readout adapter.

    Components (all initialized so `K=0` output is bit-for-bit identical to the
    unadapted population backbone):
      1. Input-feature affine gain/shift: `(1 + in_scale) * feat + in_shift`
         (compensates cross-subject electrode impedance/amplitude shift).
      2. Latent FiLM modulation: `(1 + film_gamma) * h + film_beta`.
      3. LoRA-style low-rank readout residual: `(h @ lora_A) @ lora_B`, with
         `lora_B` initialized to exact zeros.
    """

    def __init__(
        self,
        feat_dim: int,
        d_model: int,
        out_dim: int,
        lora_rank: int = 8,
    ) -> None:
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.lora_rank = int(lora_rank)

        self.in_scale = nn.Parameter(torch.zeros(self.feat_dim))
        self.in_shift = nn.Parameter(torch.zeros(self.feat_dim))
        self.film_gamma = nn.Parameter(torch.zeros(self.d_model))
        self.film_beta = nn.Parameter(torch.zeros(self.d_model))

        self.lora_A = nn.Parameter(torch.empty(self.d_model, self.lora_rank))
        self.lora_B = nn.Parameter(torch.zeros(self.lora_rank, self.out_dim))
        self.reset_to_identity()

    def reset_to_identity(self) -> None:
        with torch.no_grad():
            self.in_scale.zero_()
            self.in_shift.zero_()
            self.film_gamma.zero_()
            self.film_beta.zero_()
            nn.init.normal_(self.lora_A, mean=0.0, std=0.05)
            self.lora_B.zero_()

    def modulate_input(self, feat: torch.Tensor) -> torch.Tensor:
        return feat * (1.0 + self.in_scale) + self.in_shift

    def modulate_latent(self, h: torch.Tensor) -> torch.Tensor:
        return h * (1.0 + self.film_gamma) + self.film_beta

    def readout_residual(self, h: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(h, self.lora_A), self.lora_B)

    def l2_identity_penalty(self) -> torch.Tensor:
        """Anchor regularization pulling adaptation parameters smoothly toward identity/zero."""
        return (
            self.in_scale.square().mean()
            + self.in_shift.square().mean()
            + self.film_gamma.square().mean()
            + self.film_beta.square().mean()
            + self.lora_B.square().mean()
        )


class CausalNeuromotorPersonalizer(nn.Module):
    """L5 — Strictly Causal Population Backbone with Lightweight Subject Adapter."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        d_model: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        lora_rank: int = 8,
        dropout: float = 0.2,
        use_stft: bool = False,
        n_fft: int = 128,
        win_length: int = 128,
        hop_length: int = 125,
        n_freq_bins: int | None = 16,
        causal_align: str = "window_end",
        z_clip: float = 5.0,
        frames_per_target: int = 1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.d_model = int(d_model)
        self.use_stft = bool(use_stft)
        self.frames_per_target = int(frames_per_target)

        if self.use_stft:
            self.frontend: nn.Module = CausalSTFTFrontEnd(
                n_channels=self.n_channels,
                n_fft=n_fft,
                win_length=win_length,
                hop_length=hop_length,
                n_freq_bins=n_freq_bins,
                z_clip=z_clip,
                include_causal_rms=True,
                include_raw_last=False,
                causal_align=causal_align,
            )
            feat_dim = self.frontend.out_features
        else:
            self.frontend = TrainOnlySequenceNormalizer(n_channels=self.n_channels, z_clip=z_clip)
            feat_dim = self.n_channels

        self.feat_dim = int(feat_dim)
        self.in_proj = nn.Sequential(
            nn.Linear(self.feat_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Strictly causal local temporal conv + causal Transformer encoder
        self.local_conv = CausalConv1d(self.d_model, self.d_model, kernel_size=3, stride=1, dilation=1)
        self.local_norm = CausalChannelLayerNorm(self.d_model)
        self.local_act = nn.GELU()
        self.pos_enc = SinusoidalPositionalEncoding(self.d_model)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(d_model=self.d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
                for _ in range(int(n_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Linear(self.d_model, self.out_dim)

        # Lightweight subject-specific adapter (initialized to exact identity/zero)
        self.adapter = SubjectPersonalizationAdapter(
            feat_dim=self.feat_dim,
            d_model=self.d_model,
            out_dim=self.out_dim,
            lora_rank=lora_rank,
        )

    def frame_end_sample_index(self, frame_idx: int) -> int:
        if self.use_stft:
            return self.frontend.frame_end_sample_index(frame_idx)
        return int(frame_idx)

    @torch.no_grad()
    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalNeuromotorPersonalizer":
        self.frontend.fit_normalizer(train_sequences)
        return self

    def count_backbone_parameters(self) -> int:
        adapter_ids = {id(p) for p in self.adapter.parameters()}
        return int(sum(p.numel() for p in self.parameters() if id(p) not in adapter_ids))

    def count_adapter_parameters(self) -> int:
        return int(sum(p.numel() for p in self.adapter.parameters()))

    def count_parameters(self) -> int:
        return self.count_backbone_parameters() + self.count_adapter_parameters()

    def set_backbone_frozen(self, frozen: bool) -> None:
        adapter_ids = {id(p) for p in self.adapter.parameters()}
        for p in self.parameters():
            if id(p) in adapter_ids:
                p.requires_grad = True
            else:
                p.requires_grad = not frozen

    def forward_frames(self, x: torch.Tensor, use_adapter: bool = True) -> torch.Tensor:
        feat = self.frontend(x)
        if use_adapter:
            feat = self.adapter.modulate_input(feat)
        h = self.in_proj(feat)
        h_loc = self.local_act(self.local_norm(self.local_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = self.pos_enc(h + h_loc)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        if use_adapter:
            h_mod = self.adapter.modulate_latent(h)
            return self.head(h_mod) + self.adapter.readout_residual(h_mod)
        return self.head(h)

    def forward(self, x: torch.Tensor, use_adapter: bool = True) -> torch.Tensor:
        y_frames = self.forward_frames(x, use_adapter=use_adapter)
        k = self.frames_per_target
        if k <= 1:
            return y_frames
        B, S, D = y_frames.shape
        n_win = S // k
        if n_win < 1:
            return y_frames[:, -1:, :]
        return y_frames[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


def adapt_to_subject(
    population_model: CausalNeuromotorPersonalizer,
    cal_x: Sequence[np.ndarray | torch.Tensor],
    cal_y: Sequence[np.ndarray | torch.Tensor],
    task_type: str = "regression",
    cal_trial_ids: Sequence[Any] | None = None,
    eval_trial_ids: Sequence[Any] | None = None,
    y_mean: np.ndarray | None = None,
    y_std: np.ndarray | None = None,
    n_steps: int = 45,
    lr: float = 8e-3,
    anchor_reg: float = 5e-2,
    seed: int = 42,
) -> CausalNeuromotorPersonalizer:
    """Leakage-safe few-shot subject adaptation freezing 100% of population backbone weights.

    Strictly checks that `cal_trial_ids` and `eval_trial_ids` (when provided) are
    100% disjoint (`zero_val_leakage=True`). Never mutates `population_model`.
    If `len(cal_x) == 0`, returns an exact unadapted copy (`K = 0` zero-shot).
    """
    if cal_trial_ids is not None and eval_trial_ids is not None:
        overlap = set(cal_trial_ids).intersection(set(eval_trial_ids))
        if overlap:
            raise ValueError(
                f"Calibration/evaluation trial leakage detected! Overlapping trial IDs: {sorted(overlap)}"
            )

    set_deterministic_seed(seed)
    adapted = copy.deepcopy(population_model)
    adapted.adapter.reset_to_identity()
    if len(cal_x) == 0:
        adapted.eval()
        return adapted

    device = next(adapted.parameters()).device
    adapted.set_backbone_frozen(True)
    # Keep backbone dropout / eval behavior deterministic while adapting only adapter weights
    adapted.eval()

    t_xs = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in cal_x]
    if task_type == "regression":
        t_ys = []
        for y in cal_y:
            ya = np.asarray(y, dtype=np.float32)
            if y_mean is not None and y_std is not None:
                ya = (ya - y_mean) / y_std
            t_ys.append(torch.as_tensor(ya, dtype=torch.float32, device=device))
        loss_fn: nn.Module = nn.HuberLoss(delta=0.5)
    elif task_type == "classification":
        t_ys = [torch.as_tensor(np.asarray(y, dtype=np.int64), dtype=torch.long, device=device) for y in cal_y]
        loss_fn = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    opt = torch.optim.AdamW(adapted.adapter.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(n_steps)), eta_min=1e-4)

    for _ in range(int(n_steps)):
        opt.zero_grad(set_to_none=True)
        tot_loss = torch.zeros((), device=device)
        for xb, yb in zip(t_xs, t_ys):
            out = adapted(xb.unsqueeze(0), use_adapter=True).squeeze(0)
            if task_type == "classification":
                tot_loss = tot_loss + loss_fn(out.reshape(-1, out.shape[-1]), yb.reshape(-1))
            else:
                tot_loss = tot_loss + loss_fn(out, yb)
        loss = (tot_loss / float(len(t_xs))) + float(anchor_reg) * adapted.adapter.l2_identity_penalty()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapted.adapter.parameters(), 1.0)
        opt.step()
        sched.step()

    adapted.eval()
    return adapted


def verify_l5_causality_and_calibration_isolation(
    model: CausalNeuromotorPersonalizer,
    seq_len: int = 60,
    cut_frame: int | None = None,
    seed: int = 123,
) -> dict[str, Any]:
    """Prove exact causality, zero-shot identity, frozen backbone, and overlap rejection."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(2, int(seq_len), model.n_channels, generator=gen).to(device)

    # 1. Zero-shot identity equivalence before adaptation
    model.adapter.reset_to_identity()
    with torch.no_grad():
        y_no_ad = model.forward_frames(x, use_adapter=False)
        y_zero_ad = model.forward_frames(x, use_adapter=True)
    max_zeroshot_diff = float((y_no_ad - y_zero_ad).abs().max().item())

    # 2. Adapt on synthetic calibration trials and verify backbone frozen + overlap rejected
    n_frames = int(y_no_ad.shape[1])
    n_tgt = n_frames // max(1, model.frames_per_target)
    cal_x = [torch.randn(seq_len, model.n_channels, generator=gen).numpy() for _ in range(2)]
    cal_y = [torch.randn(n_tgt, model.out_dim, generator=gen).numpy() for _ in range(2)]

    overlap_rejected = False
    try:
        adapt_to_subject(
            model, cal_x, cal_y, task_type="regression",
            cal_trial_ids=["t0", "t1"], eval_trial_ids=["t1", "t2"], n_steps=5, seed=seed,
        )
    except ValueError:
        overlap_rejected = True

    adapted = adapt_to_subject(
        model, cal_x, cal_y, task_type="regression",
        cal_trial_ids=["t0", "t1"], eval_trial_ids=["t2", "t3"], n_steps=10, seed=seed,
    )

    backbone_frozen_exact = True
    for (k1, v1), (k2, v2) in zip(model.state_dict().items(), adapted.state_dict().items()):
        if not k1.startswith("adapter."):
            if not torch.equal(v1, v2):
                backbone_frozen_exact = False
                break
    adapter_changed = any(
        not torch.equal(v1, v2)
        for (k1, v1), (k2, v2) in zip(model.adapter.state_dict().items(), adapted.adapter.state_dict().items())
    )

    # 3. Strict temporal causality on ADAPTED model (forward + autograd)
    cf = (n_frames // 2) if cut_frame is None else int(cut_frame)
    future_start = adapted.frame_end_sample_index(cf) + 1
    with torch.no_grad():
        y_base = adapted.forward_frames(x, use_adapter=True)
    x_pert = x.clone()
    x_pert[:, future_start:, :] += 50.0 * torch.randn(
        2, seq_len - future_start, model.n_channels, generator=gen
    ).to(device)
    with torch.no_grad():
        y_pert = adapted.forward_frames(x_pert, use_adapter=True)
    max_forward_diff = float((y_base[:, : cf + 1, :] - y_pert[:, : cf + 1, :]).abs().max().item())

    x_g = x.clone().detach().requires_grad_(True)
    y_g = adapted.forward_frames(x_g, use_adapter=True)
    y_g[:, : cf + 1, :].sum().backward()
    assert x_g.grad is not None
    max_future_grad = float(x_g.grad[:, future_start:, :].abs().max().item())
    max_past_grad = float(x_g.grad[:, :future_start, :].abs().max().item())

    return {
        "n_frames": n_frames,
        "cut_frame": cf,
        "future_start_sample": future_start,
        "max_zeroshot_diff": max_zeroshot_diff,
        "overlap_rejected": overlap_rejected,
        "backbone_frozen_exact": backbone_frozen_exact,
        "adapter_updated": adapter_changed,
        "max_forward_diff": max_forward_diff,
        "max_future_grad": max_future_grad,
        "max_past_grad": max_past_grad,
        "strictly_causal": bool(max_forward_diff == 0.0 and max_future_grad == 0.0),
        "isolation_verified": bool(
            max_zeroshot_diff == 0.0 and overlap_rejected and backbone_frozen_exact and adapter_changed
        ),
    }
