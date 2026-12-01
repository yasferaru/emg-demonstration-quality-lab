"""L6 — Strictly Causal Force-Aware Conditional Flow Matching (Rectified / OT-CFM).

Architectural alignment & scope audit vs. workspace `learned_registry.json` (L6)
and ForceBand reference (`output/methods/source_snapshots/forceband_commit.json`,
commit `4e02176289acb3b70121ead16f3d1272a0b0d67d`):
  1. ForceBand's downstream *robot* flow-matching policy requires a simulator or
     physical robot, embodiment retargeting, and task-outcome supervision, which
     is explicitly `NOT_EVALUABLE_ON_CURRENT_DATA` (no robot actuation is
     claimed or performed here).
  2. Task 05I L6 implements **Force-Aware Conditional Flow Matching** for offline
     causal EMG-to-Force / EMG-to-Kinematics trajectory decoding and predictive
     uncertainty quantification (`CausalEMGFlowMatcher`):
     - **Optimal-Transport / Rectified Conditional Flow Path:**
       `x_t = (1 - t) * z + t * y`, `z ~ N(0, I)`, target velocity `v* = y - z`.
     - **Strictly Causal EMG Conditioner (`c = Enc_causal(x_EMG)`):**
       Left-only zero-padded causal STFT or train-only normalized sequence encoder
       + upper-triangular masked causal Transformer (`j > i` blocked,
       `force_history=False`, `task_label_input=False`).
     - **Causal Conditional Vector Field `v_theta(x_t, t, c)`:**
       Sinusoidal flow-time embedding + FiLM-conditioned residual MLP + left-padded
       causal 1D conv refinement (zero lookahead across ODE integration steps!).
     - **Deterministic Euler / Heun ODE Solvers:**
       Produces deterministic `z = 0` MAP/mean path predictions AND multi-sample
       (`M = 8`) deterministic posterior ensembles yielding intrinsic trajectory
       dispersion `sigma_flow` as an uncertainty / OOD confidence indicator.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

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

FLOW_MATCHING_REFERENCE_AUDIT: dict[str, Any] = {
    "registry_file": "output/methods/learned_registry.json",
    "reference_commit": "4e02176289acb3b70121ead16f3d1272a0b0d67d",
    "external_checkpoint_used": False,
    "weight_initialization": "from_scratch_deterministic_permitted_train_only",
    "robot_actuation_or_policy_rollout_claimed": False,
    "scope_note": (
        "Evaluates offline causal conditional flow matching for EMG-to-force/kinematic "
        "trajectory decoding and posterior dispersion (sigma_flow) on permitted datasets; "
        "closed-loop robot policy actuation remains out of scope and unevaluable without a robot/simulator."
    ),
    "enforced_controls": {
        "force_history": False,
        "task_label_input": False,
        "causal_only": True,
        "zero_val_leakage": True,
    },
}


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal Fourier embedding for continuous flow time `t in [0, 1]`."""

    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = int(dim)
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32) * (-math.log(1000.0) / max(1, half - 1))
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B, 1, 1) or (B,) -> (B, 1, dim)
        t_flat = t.reshape(-1, 1).to(dtype=torch.float32)
        args = t_flat * self.freqs.to(device=t.device).unsqueeze(0) * (2.0 * math.pi)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb.unsqueeze(1).to(dtype=t.dtype)


class CausalEMGConditioner(nn.Module):
    """Strictly causal EMG encoder producing per-target conditioning `c: (B, L, d_cond)`."""

    def __init__(
        self,
        n_channels: int,
        d_cond: int = 48,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        dropout: float = 0.15,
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
        self.n_channels = int(n_channels)
        self.d_cond = int(d_cond)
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
            in_dim = self.frontend.out_features
        else:
            self.frontend = TrainOnlySequenceNormalizer(n_channels=self.n_channels, z_clip=z_clip)
            in_dim = self.n_channels

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, self.d_cond),
            nn.LayerNorm(self.d_cond),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_conv = CausalConv1d(self.d_cond, self.d_cond, kernel_size=3, stride=1, dilation=1)
        self.local_norm = CausalChannelLayerNorm(self.d_cond)
        self.local_act = nn.GELU()
        self.pos_enc = SinusoidalPositionalEncoding(self.d_cond)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(d_model=self.d_cond, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
                for _ in range(int(n_layers))
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_cond)

    def frame_end_sample_index(self, frame_idx: int) -> int:
        if self.use_stft:
            return self.frontend.frame_end_sample_index(frame_idx)
        return int(frame_idx)

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalEMGConditioner":
        self.frontend.fit_normalizer(train_sequences)
        return self

    def forward(self, x_emg: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.frontend(x_emg))
        h_loc = self.local_act(self.local_norm(self.local_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = self.pos_enc(h + h_loc)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        k = self.frames_per_target
        if k <= 1:
            return h
        B, S, D = h.shape
        n_win = S // k
        if n_win < 1:
            return h[:, -1:, :]
        return h[:, : n_win * k, :].reshape(B, n_win, k, D).mean(dim=2)


class CausalConditionalVelocityNet(nn.Module):
    """Strictly causal conditional vector field `v_theta(x_t, t, c)`.

    Uses sinusoidal time embedding + FiLM modulation + left-padded causal 1D
    convolution so ODE trajectories couple neighboring past frames smoothly while
    maintaining exact `0.0` sensitivity to future frames `> w`.
    """

    def __init__(
        self,
        out_dim: int,
        d_cond: int = 48,
        d_hidden: int = 64,
        d_time: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.time_emb = SinusoidalTimeEmbedding(d_time)
        self.time_mlp = nn.Sequential(
            nn.Linear(d_time, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 2 * d_hidden),  # FiLM (scale, shift)
        )
        self.in_proj = nn.Linear(self.out_dim + int(d_cond), d_hidden)
        self.norm1 = nn.LayerNorm(d_hidden)
        self.causal_conv = CausalConv1d(d_hidden, d_hidden, kernel_size=3, stride=1, dilation=1)
        self.conv_norm = CausalChannelLayerNorm(d_hidden)
        self.res_mlp = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
        )
        self.out_norm = nn.LayerNorm(d_hidden)
        self.out_proj = nn.Linear(d_hidden, self.out_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # x_t: (B, L, out_dim), t: (B, 1, 1), c: (B, L, d_cond)
        t_film = self.time_mlp(self.time_emb(t))  # (B, 1, 2*d_hidden)
        scale, shift = t_film.chunk(2, dim=-1)
        h = self.in_proj(torch.cat([x_t, c], dim=-1))
        h = self.norm1(h) * (1.0 + scale) + shift
        h_c = F.silu(self.conv_norm(self.causal_conv(h.transpose(1, 2)))).transpose(1, 2)
        h = h + h_c
        h = h + self.res_mlp(h)
        return self.out_proj(self.out_norm(h))


class CausalEMGFlowMatcher(nn.Module):
    """L6 — Strictly Causal Force-Aware Optimal-Transport Conditional Flow Matcher."""

    def __init__(
        self,
        n_channels: int,
        out_dim: int,
        d_cond: int = 48,
        d_vf: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 96,
        dropout: float = 0.15,
        use_stft: bool = True,
        n_fft: int = 128,
        win_length: int = 128,
        hop_length: int = 125,
        n_freq_bins: int | None = 16,
        causal_align: str = "window_end",
        z_clip: float = 5.0,
        frames_per_target: int = 1,
        endpoint_loss_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.out_dim = int(out_dim)
        self.frames_per_target = int(frames_per_target)
        self.endpoint_loss_weight = float(endpoint_loss_weight)

        self.conditioner = CausalEMGConditioner(
            n_channels=n_channels,
            d_cond=d_cond,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            use_stft=use_stft,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_freq_bins=n_freq_bins,
            causal_align=causal_align,
            z_clip=z_clip,
            frames_per_target=frames_per_target,
        )
        self.vf = CausalConditionalVelocityNet(
            out_dim=out_dim,
            d_cond=d_cond,
            d_hidden=d_vf,
            d_time=32,
            dropout=min(0.1, dropout),
        )

    def target_end_sample_index(self, target_idx: int) -> int:
        last_frame = (int(target_idx) + 1) * max(1, self.frames_per_target) - 1
        return self.conditioner.frame_end_sample_index(last_frame)

    def fit_normalizer(
        self, train_sequences: Sequence[torch.Tensor] | torch.Tensor
    ) -> "CausalEMGFlowMatcher":
        self.conditioner.fit_normalizer(train_sequences)
        return self

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def flow_matching_loss(
        self,
        x_emg: torch.Tensor,
        y_target: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Rectified / OT-CFM training loss: `x_t = (1 - t) z + t y`, `v* = y - z`."""
        c = self.conditioner(x_emg)  # (B, L, d_cond)
        B, L, D = y_target.shape
        device = y_target.device

        # Sample flow time t ~ Uniform(0, 1) and prior noise z ~ N(0, I) deterministically
        t_cpu = torch.rand((B, 1, 1), generator=generator, dtype=torch.float32)
        z_cpu = torch.randn((B, L, D), generator=generator, dtype=torch.float32)
        t = t_cpu.to(device=device, dtype=y_target.dtype)
        z = z_cpu.to(device=device, dtype=y_target.dtype)

        x_t = (1.0 - t) * z + t * y_target
        v_target = y_target - z
        v_pred = self.vf(x_t, t, c)

        v_loss = F.huber_loss(v_pred, v_target, delta=1.0)
        # 1-step endpoint consistency: x_t + (1 - t) * v* == y_target
        y_hat_1 = x_t + (1.0 - t) * v_pred
        ep_loss = F.huber_loss(y_hat_1, y_target, delta=0.5)
        total = v_loss + self.endpoint_loss_weight * ep_loss
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_velocity": float(v_loss.detach().item()),
            "loss_endpoint": float(ep_loss.detach().item()),
        }

    def integrate_ode(
        self,
        c: torch.Tensor,
        z_init: torch.Tensor,
        n_steps: int = 8,
        solver: str = "heun",
    ) -> torch.Tensor:
        """Integrate `dx/dt = v_theta(x_t, t, c)` from `t=0` to `t=1` deterministically."""
        if solver not in ("euler", "heun"):
            raise ValueError(f"Unsupported ODE solver: {solver}")
        n_steps = max(1, int(n_steps))
        dt = 1.0 / float(n_steps)
        x = z_init
        B = x.shape[0]
        device = x.device
        dtype = x.dtype

        for step in range(n_steps):
            t0 = torch.full((B, 1, 1), step * dt, device=device, dtype=dtype)
            v0 = self.vf(x, t0, c)
            if solver == "euler":
                x = x + dt * v0
            else:
                x_mid = x + dt * v0
                t1 = torch.full((B, 1, 1), (step + 1) * dt, device=device, dtype=dtype)
                v1 = self.vf(x_mid, t1, c)
                x = x + 0.5 * dt * (v0 + v1)
        return x

    def predict_deterministic(
        self,
        x_emg: torch.Tensor,
        n_steps: int = 8,
        solver: str = "heun",
    ) -> torch.Tensor:
        """Deterministic `z = 0` ODE trajectory integration `(B, L, out_dim)`."""
        c = self.conditioner(x_emg)
        B, L, _ = c.shape
        z0 = torch.zeros((B, L, self.out_dim), device=c.device, dtype=c.dtype)
        return self.integrate_ode(c, z0, n_steps=n_steps, solver=solver)

    def sample_ensemble(
        self,
        x_emg: torch.Tensor,
        n_samples: int = 8,
        n_steps: int = 8,
        solver: str = "heun",
        prior_std: float = 1.0,
        seed: int = 42,
    ) -> dict[str, torch.Tensor]:
        """Integrate `M` deterministic-seed posterior flow samples for point + uncertainty estimates.

        Returns dict with:
          - `samples`: `(M, B, L, out_dim)`
          - `mean`: `(B, L, out_dim)` (posterior ensemble mean)
          - `std`: `(B, L, out_dim)` (predictive flow dispersion `sigma_flow`)
          - `det`: `(B, L, out_dim)` (deterministic `z = 0` ODE path)
        """
        c = self.conditioner(x_emg)  # (B, L, d_cond)
        B, L, D_c = c.shape
        M = max(1, int(n_samples))

        # Deterministic z=0 path
        z0 = torch.zeros((B, L, self.out_dim), device=c.device, dtype=c.dtype)
        y_det = self.integrate_ode(c, z0, n_steps=n_steps, solver=solver)

        # Integrate M deterministic-seed posterior draws (per-draw loop preserves exact 0.0 ULP causality)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z_draws = (
            torch.randn((M, B, L, self.out_dim), generator=gen, dtype=torch.float32)
            * float(prior_std)
        ).to(device=c.device, dtype=c.dtype)
        samples = torch.stack(
            [self.integrate_ode(c, z_draws[m], n_steps=n_steps, solver=solver) for m in range(M)],
            dim=0,
        )
        mean = samples.mean(dim=0)
        std = samples.std(dim=0, unbiased=False) if M > 1 else torch.zeros_like(mean)
        return {"samples": samples, "mean": mean, "std": std, "det": y_det}


def verify_l6_causality_and_ode_determinism(
    model: CausalEMGFlowMatcher,
    seq_len: int = 1000,
    cut_target: int | None = None,
    n_steps: int = 8,
    n_samples: int = 6,
    seed: int = 123,
) -> dict[str, Any]:
    """Prove exact EMG causality across ODE integration + exact ODE determinism."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(2, int(seq_len), model.n_channels, generator=gen).to(device)

    with torch.no_grad():
        ens1 = model.sample_ensemble(x, n_samples=n_samples, n_steps=n_steps, solver="heun", seed=seed)
        ens2 = model.sample_ensemble(x, n_samples=n_samples, n_steps=n_steps, solver="heun", seed=seed)
        eul1 = model.predict_deterministic(x, n_steps=n_steps, solver="euler")
        eul2 = model.predict_deterministic(x, n_steps=n_steps, solver="euler")

    max_heun_repro_diff = float((ens1["samples"] - ens2["samples"]).abs().max().item())
    max_euler_repro_diff = float((eul1 - eul2).abs().max().item())
    mean_sigma_flow = float(ens1["std"].mean().item())

    n_tgt = int(ens1["det"].shape[1])
    ct = (n_tgt // 2) if cut_target is None else int(cut_target)
    future_start = model.target_end_sample_index(ct) + 1

    # 1. Forward future-EMG perturbation invariance (both z=0 path & M-sample ensemble!)
    x_pert = x.clone()
    x_pert[:, future_start:, :] += 50.0 * torch.randn(
        2, seq_len - future_start, model.n_channels, generator=gen
    ).to(device)
    with torch.no_grad():
        ens_pert = model.sample_ensemble(x_pert, n_samples=n_samples, n_steps=n_steps, solver="heun", seed=seed)
    max_det_future_diff = float((ens1["det"][:, : ct + 1, :] - ens_pert["det"][:, : ct + 1, :]).abs().max().item())
    max_ens_future_diff = float(
        (ens1["samples"][:, :, : ct + 1, :] - ens_pert["samples"][:, :, : ct + 1, :]).abs().max().item()
    )

    # 2. Autograd future-gradient check through multi-step Heun ODE
    x_g = x.clone().detach().requires_grad_(True)
    y_g = model.predict_deterministic(x_g, n_steps=n_steps, solver="heun")
    y_g[:, : ct + 1, :].sum().backward()
    assert x_g.grad is not None
    max_future_grad = float(x_g.grad[:, future_start:, :].abs().max().item())
    max_past_grad = float(x_g.grad[:, :future_start, :].abs().max().item())

    if was_training:
        model.train()

    return {
        "n_targets": n_tgt,
        "cut_target": ct,
        "future_start_sample": future_start,
        "max_det_future_diff": max_det_future_diff,
        "max_ens_future_diff": max_ens_future_diff,
        "max_future_grad": max_future_grad,
        "max_past_grad": max_past_grad,
        "max_heun_repro_diff": max_heun_repro_diff,
        "max_euler_repro_diff": max_euler_repro_diff,
        "mean_sigma_flow": mean_sigma_flow,
        "strictly_causal": bool(
            max_det_future_diff == 0.0 and max_ens_future_diff == 0.0 and max_future_grad == 0.0
        ),
        "ode_deterministic": bool(max_heun_repro_diff == 0.0 and max_euler_repro_diff == 0.0),
        "uncertainty_nonzero": bool(mean_sigma_flow > 0.0),
    }
