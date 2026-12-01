"""quality-stage.1 — Realistic Controlled Artifact & Corruption Injector.

Implements physically grounded, parameterized, deterministic sEMG and multimodal
corruption generators with exact sample-level and window-level ground-truth masks:

  1. `electrode_detachment`: Open-circuit / floating high-impedance channel dropout
     (physiological EMG attenuated toward zero + low-level thermal/mains pickup +
     optional intermittent contact crackle on single or subset of channels).
  2. `powerline_hum`: Realistic mains interference (50 Hz / 60 Hz + 2nd/3rd
     harmonics, strictly guarded by Nyquist < 0.95 * fs/2) with slow amplitude &
     phase modulation.
  3. `motion_drift_burst`: Low-frequency (< 20 Hz) mechanical electrode-skin drift
     + non-stationary impulsive cable-tug transients.
  4. `rail_clipping`: Hard/soft digital amplifier saturation clamping channels to
     train-calibrated amplitude rails (mild / moderate / severe).
  5. `desync_freeze_dropout`: Sensor packet freeze (stale-frame hold on EMG) and/or
     dropped / NaN-corrupted / frozen auxiliary vision/IMU modality stream.

Scientific integrity guarantees:
  - Strictly deterministic given `seed`.
  - Clean regions outside injected [start_idx, end_idx) spans and unaffected channels
    are preserved bit-for-bit (`max_diff == 0.0`).
  - Explicit provenance tag: `annotation_source = "controlled_synthetic_gt"`.
  - Feature-level corruption helper is also provided for envelope-only releases
    (e.g., HySER 2.0.0 256-ch MAV/RMS derived matrices) with transparent labeling.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy import signal

ARTIFACT_TYPES: tuple[str, ...] = (
    "electrode_detachment",
    "powerline_hum",
    "motion_drift_burst",
    "rail_clipping",
    "desync_freeze_dropout",
)

SEVERITY_TIERS: tuple[str, ...] = ("mild", "moderate", "severe")

# Calibrated physical distortion parameters per severity tier
SEVERITY_PARAMS: dict[str, dict[str, float]] = {
    "mild": {
        "detach_atten": 0.05,
        "detach_noise_scale": 0.12,
        "detach_chan_frac": 0.125,
        "hum_amp_ratio": 1.2,
        "drift_amp_ratio": 2.2,
        "impulse_amp_ratio": 4.5,
        "rail_quantile": 0.90,
        "freeze_run_frac": 0.25,
        "aux_noise_std": 1.5,
        "env_scale_mult": 2.5,
    },
    "moderate": {
        "detach_atten": 0.015,
        "detach_noise_scale": 0.06,
        "detach_chan_frac": 0.25,
        "hum_amp_ratio": 2.5,
        "drift_amp_ratio": 4.5,
        "impulse_amp_ratio": 8.0,
        "rail_quantile": 0.72,
        "freeze_run_frac": 0.45,
        "aux_noise_std": 3.5,
        "env_scale_mult": 5.0,
    },
    "severe": {
        "detach_atten": 0.002,
        "detach_noise_scale": 0.02,
        "detach_chan_frac": 0.375,
        "hum_amp_ratio": 5.0,
        "drift_amp_ratio": 8.5,
        "impulse_amp_ratio": 14.0,
        "rail_quantile": 0.50,
        "freeze_run_frac": 0.70,
        "aux_noise_std": 7.0,
        "env_scale_mult": 10.0,
    },
}


@dataclass
class ArtifactEvent:
    event_id: int
    window_idx: int
    artifact_type: str
    severity_tier: str
    affected_channels: list[int]
    start_idx: int
    end_idx: int
    snr_db: float
    distortion_rms: float
    annotation_source: str = "controlled_synthetic_gt"
    aux_affected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InjectionResult:
    corrupted_emg: np.ndarray
    corrupted_aux: np.ndarray | None
    sample_mask: np.ndarray          # bool, same shape as corrupted_emg (W, T, C) or (T, C)
    window_labels: np.ndarray        # int (W,) 0=clean, 1=corrupted
    window_artifact_types: list[str] # len W, "clean" or artifact_type
    window_severities: list[str]     # len W, "none" or severity_tier
    events: list[ArtifactEvent]
    metadata: dict[str, Any]


def _compute_snr_db(clean_seg: np.ndarray, corrupt_seg: np.ndarray) -> tuple[float, float]:
    diff = corrupt_seg - clean_seg
    sig_pow = float(np.mean(clean_seg ** 2))
    err_pow = float(np.mean(diff ** 2))
    dist_rms = float(math.sqrt(max(err_pow, 0.0)))
    if err_pow <= 1e-24:
        return 120.0, 0.0
    if sig_pow <= 1e-24:
        return -60.0, dist_rms
    return float(10.0 * math.log10(sig_pow / err_pow)), dist_rms


def _select_channels(n_channels: int, frac: float, rng: np.random.Generator, min_ch: int = 1) -> list[int]:
    k = max(min_ch, min(n_channels, int(round(n_channels * frac))))
    chosen = rng.choice(n_channels, size=k, replace=False)
    return sorted(int(c) for c in chosen)


def inject_single_window_artifact(
    clean_window: np.ndarray,
    fs: float,
    artifact_type: str,
    severity_tier: str = "moderate",
    rng: np.random.Generator | None = None,
    affected_channels: Sequence[int] | None = None,
    start_idx: int | None = None,
    end_idx: int | None = None,
    channel_stds: np.ndarray | None = None,
    channel_rail_limits: np.ndarray | None = None,
    mains_freq_hz: float = 50.0,
    clean_aux_window: np.ndarray | None = None,
    aux_mode: str = "nan_drop",
    event_id: int = 0,
    window_idx: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, ArtifactEvent]:
    """Inject a single physically grounded artifact into a (T, C) EMG window.

    Returns (corrupted_emg, corrupted_aux, sample_mask_TC, event).
    Clean samples outside [start_idx, end_idx) and unaffected channels remain
    bit-for-bit identical to `clean_window`.
    """
    if artifact_type not in ARTIFACT_TYPES:
        raise ValueError(f"Unknown artifact_type={artifact_type!r}; expected one of {ARTIFACT_TYPES}")
    if severity_tier not in SEVERITY_TIERS:
        raise ValueError(f"Unknown severity_tier={severity_tier!r}; expected one of {SEVERITY_TIERS}")
    if fs <= 0:
        raise ValueError(f"Sampling rate fs must be positive, got {fs}")

    rng = rng if rng is not None else np.random.default_rng(0)
    x_clean = np.asarray(clean_window, dtype=np.float64)
    if x_clean.ndim != 2:
        raise ValueError(f"Expected 2D (T, C) clean_window, got shape {x_clean.shape}")
    T, C = x_clean.shape
    x_out = x_clean.copy()
    mask = np.zeros((T, C), dtype=bool)
    aux_out = None if clean_aux_window is None else np.asarray(clean_aux_window, dtype=np.float64).copy()
    aux_affected = False

    params = SEVERITY_PARAMS[severity_tier]
    ch_std = (
        np.asarray(channel_stds, dtype=np.float64)
        if channel_stds is not None
        else np.maximum(np.std(x_clean, axis=0), 1e-6)
    )
    ch_std = np.where(ch_std > 1e-8, ch_std, 1.0)

    s0 = 0 if start_idx is None else max(0, min(T - 1, int(start_idx)))
    s1 = T if end_idx is None else max(s0 + 1, min(T, int(end_idx)))
    seg_len = s1 - s0
    t_sec = np.arange(seg_len, dtype=np.float64) / float(fs)
    nyq = 0.5 * float(fs)

    if affected_channels is None:
        if artifact_type == "electrode_detachment":
            chans = _select_channels(C, params["detach_chan_frac"], rng, min_ch=1)
        elif artifact_type == "powerline_hum":
            chans = list(range(C))  # mains couples across the array
        elif artifact_type == "motion_drift_burst":
            chans = _select_channels(C, max(0.5, params["detach_chan_frac"] * 2.0), rng, min_ch=1)
        elif artifact_type == "rail_clipping":
            chans = _select_channels(C, max(0.35, params["detach_chan_frac"] * 2.0), rng, min_ch=1)
        else:  # desync_freeze_dropout
            chans = list(range(C))
    else:
        chans = sorted(set(int(c) for c in affected_channels if 0 <= int(c) < C))
        if not chans:
            chans = [0]

    if artifact_type == "electrode_detachment":
        atten = params["detach_atten"]
        noise_scale = params["detach_noise_scale"]
        for c in chans:
            # Open-circuit: physiological signal collapses to near-zero, plus faint
            # thermal/high-impedance environmental noise + occasional static pop
            base_seg = x_clean[s0:s1, c]
            dc_float = float(rng.normal(0.0, 0.05 * ch_std[c]))
            thermal = rng.normal(0.0, noise_scale * ch_std[c], size=seg_len)
            hum_pickup = np.zeros(seg_len, dtype=np.float64)
            if mains_freq_hz < 0.92 * nyq:
                phi = float(rng.uniform(0.0, 2.0 * np.pi))
                hum_pickup = (0.15 * noise_scale * ch_std[c]) * np.sin(2.0 * np.pi * mains_freq_hz * t_sec + phi)
            x_out[s0:s1, c] = atten * base_seg + dc_float + thermal + hum_pickup
            mask[s0:s1, c] = True

    elif artifact_type == "powerline_hum":
        amp_ratio = params["hum_amp_ratio"]
        # Guard mains fundamental and 2nd/3rd harmonics strictly below 0.92 * Nyquist
        harmonics = []
        for h, rel in ((1, 1.0), (2, 0.35), (3, 0.18)):
            fh = h * float(mains_freq_hz)
            if fh < 0.92 * nyq:
                harmonics.append((fh, rel))
        if not harmonics:
            # Fallback if fs is extremely low: inject narrowband tone at 0.45 * Nyquist
            harmonics = [(0.45 * nyq, 1.0)]
        f_mod = float(rng.uniform(0.4, 1.5))
        mod_env = 1.0 + 0.15 * np.sin(2.0 * np.pi * f_mod * t_sec + float(rng.uniform(0, 2 * np.pi)))
        for c in chans:
            phase0 = float(rng.uniform(0.0, 2.0 * np.pi))
            hum = np.zeros(seg_len, dtype=np.float64)
            for fh, rel in harmonics:
                ph = phase0 * (fh / harmonics[0][0]) + float(rng.uniform(-0.15, 0.15))
                hum += rel * np.sin(2.0 * np.pi * fh * t_sec + ph)
            hum_norm = hum / max(float(np.std(hum)), 1e-8)
            x_out[s0:s1, c] = x_clean[s0:s1, c] + (amp_ratio * ch_std[c]) * mod_env * hum_norm
            mask[s0:s1, c] = True

    elif artifact_type == "motion_drift_burst":
        drift_ratio = params["drift_amp_ratio"]
        imp_ratio = params["impulse_amp_ratio"]
        # Low-frequency (< 20 Hz, Nyquist-guarded) baseline wander + Gaussian-windowed impulsive tug
        f1 = min(float(rng.uniform(1.0, 4.5)), 0.18 * nyq)
        f2 = min(float(rng.uniform(5.0, 12.0)), 0.35 * nyq)
        t_center = float(rng.uniform(0.25, 0.75)) * max(t_sec[-1], 1.0 / fs)
        sigma_t = max(2.0 / fs, float(rng.uniform(0.008, 0.025)))
        tug_env = np.exp(-0.5 * ((t_sec - t_center) / sigma_t) ** 2)
        tug_sign = float(rng.choice([-1.0, 1.0]))
        for c in chans:
            p1 = float(rng.uniform(0, 2 * np.pi))
            p2 = float(rng.uniform(0, 2 * np.pi))
            wander = 0.75 * np.sin(2.0 * np.pi * f1 * t_sec + p1) + 0.45 * np.sin(2.0 * np.pi * f2 * t_sec + p2)
            # Add gentle linear baseline ramp
            ramp = np.linspace(-0.5, 0.5, seg_len) * float(rng.choice([-1.0, 1.0]))
            impulse = tug_sign * tug_env * (1.0 + 0.2 * np.sin(2.0 * np.pi * min(15.0, 0.4 * nyq) * t_sec))
            x_out[s0:s1, c] = (
                x_clean[s0:s1, c]
                + (drift_ratio * ch_std[c]) * (wander + ramp)
                + (imp_ratio * ch_std[c]) * impulse
            )
            mask[s0:s1, c] = True

    elif artifact_type == "rail_clipping":
        q_rail = params["rail_quantile"]
        for c in chans:
            if channel_rail_limits is not None and np.isfinite(channel_rail_limits[c]) and channel_rail_limits[c] > 0:
                rail = float(channel_rail_limits[c]) * q_rail
            else:
                abs_seg = np.abs(x_clean[s0:s1, c])
                rail = float(np.quantile(abs_seg, q_rail))
                if rail < 1e-8:
                    rail = float(0.8 * ch_std[c])
            # Amplify mildly before hard clamp so rail occupancy clearly reflects amplifier saturation
            gain = 1.0 + (1.0 - q_rail) * 2.5
            amplified = gain * x_clean[s0:s1, c]
            x_out[s0:s1, c] = np.clip(amplified, -rail, rail)
            mask[s0:s1, c] = True

    elif artifact_type == "desync_freeze_dropout":
        freeze_frac = params["freeze_run_frac"]
        freeze_len = max(3, min(seg_len, int(round(seg_len * freeze_frac))))
        f_start = s0 + int(rng.integers(0, max(1, seg_len - freeze_len + 1)))
        f_end = min(s1, f_start + freeze_len)
        for c in chans:
            # Stale-frame packet hold: channel freezes at held sample value
            held_val = x_clean[f_start, c]
            x_out[f_start:f_end, c] = held_val
            mask[f_start:f_end, c] = True
        if aux_out is not None:
            aux_affected = True
            if aux_mode == "nan_drop":
                aux_out[...] = np.nan
            elif aux_mode == "zero_drop":
                aux_out[...] = 0.0
            elif aux_mode == "freeze":
                if aux_out.ndim == 2 and len(aux_out) > 1:
                    aux_out[1:] = aux_out[0:1]
                else:
                    aux_out[...] = 0.0
            elif aux_mode == "noisy":
                aux_std = np.maximum(np.nanstd(aux_out, axis=0), 1e-3)
                aux_out = aux_out + rng.normal(0.0, params["aux_noise_std"] * aux_std, size=aux_out.shape)
            else:
                aux_out[...] = np.nan

    snr_db, dist_rms = _compute_snr_db(x_clean[s0:s1, chans], x_out[s0:s1, chans])
    ev = ArtifactEvent(
        event_id=int(event_id),
        window_idx=int(window_idx),
        artifact_type=artifact_type,
        severity_tier=severity_tier,
        affected_channels=chans,
        start_idx=int(s0),
        end_idx=int(s1),
        snr_db=float(snr_db),
        distortion_rms=float(dist_rms),
        annotation_source="controlled_synthetic_gt",
        aux_affected=bool(aux_affected),
    )
    return x_out, aux_out, mask, ev


def inject_artifact_batch(
    clean_windows: np.ndarray,
    fs: float,
    corruption_fraction: float = 0.40,
    artifact_types: Sequence[str] = ARTIFACT_TYPES,
    severity_tiers: Sequence[str] = SEVERITY_TIERS,
    seed: int = 42,
    train_channel_stds: np.ndarray | None = None,
    train_channel_rails: np.ndarray | None = None,
    mains_freq_hz: float = 50.0,
    clean_aux_windows: np.ndarray | None = None,
    aux_mode: str = "nan_drop",
    partial_span: bool = False,
) -> InjectionResult:
    """Deterministically inject controlled artifacts into a batch of (W, T, C) windows.

    Zero leakage: `train_channel_stds` and `train_channel_rails` should be computed
    from clean training windows when available.
    """
    X = np.asarray(clean_windows, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"Expected 3D (W, T, C) clean_windows, got shape {X.shape}")
    W, T, C = X.shape
    rng = np.random.default_rng(int(seed))

    X_out = X.copy()
    aux_out = None if clean_aux_windows is None else np.asarray(clean_aux_windows, dtype=np.float64).copy()
    sample_mask = np.zeros((W, T, C), dtype=bool)
    win_labels = np.zeros(W, dtype=np.int64)
    win_types = ["clean"] * W
    win_sevs = ["none"] * W
    events: list[ArtifactEvent] = []

    n_corrupt = int(round(W * float(np.clip(corruption_fraction, 0.0, 1.0))))
    if n_corrupt > 0:
        corrupt_indices = sorted(int(i) for i in rng.choice(W, size=n_corrupt, replace=False))
    else:
        corrupt_indices = []

    types_list = list(artifact_types)
    sevs_list = list(severity_tiers)

    for ev_idx, w_idx in enumerate(corrupt_indices):
        a_type = types_list[ev_idx % len(types_list)]
        sev = sevs_list[(ev_idx // len(types_list)) % len(sevs_list)]
        if partial_span and T >= 20:
            s0 = int(rng.integers(0, max(1, T // 3)))
            s1 = int(rng.integers(max(s0 + T // 3, s0 + 4), T + 1))
        else:
            s0, s1 = 0, T

        aux_in = None if aux_out is None else aux_out[w_idx]
        xc, ac, m, ev = inject_single_window_artifact(
            clean_window=X[w_idx],
            fs=fs,
            artifact_type=a_type,
            severity_tier=sev,
            rng=rng,
            start_idx=s0,
            end_idx=s1,
            channel_stds=train_channel_stds,
            channel_rail_limits=train_channel_rails,
            mains_freq_hz=mains_freq_hz,
            clean_aux_window=aux_in,
            aux_mode=aux_mode,
            event_id=ev_idx,
            window_idx=w_idx,
        )
        X_out[w_idx] = xc
        if aux_out is not None and ac is not None:
            aux_out[w_idx] = ac
        sample_mask[w_idx] = m
        win_labels[w_idx] = 1
        win_types[w_idx] = a_type
        win_sevs[w_idx] = sev
        events.append(ev)

    meta = {
        "n_windows": int(W),
        "n_corrupted": int(len(corrupt_indices)),
        "n_clean": int(W - len(corrupt_indices)),
        "fs": float(fs),
        "mains_freq_hz": float(mains_freq_hz),
        "seed": int(seed),
        "artifact_types": types_list,
        "severity_tiers": sevs_list,
        "annotation_source": "controlled_synthetic_gt",
    }
    return InjectionResult(
        corrupted_emg=X_out,
        corrupted_aux=aux_out,
        sample_mask=sample_mask,
        window_labels=win_labels,
        window_artifact_types=win_types,
        window_severities=win_sevs,
        events=events,
        metadata=meta,
    )


def inject_envelope_feature_artifacts(
    clean_features: np.ndarray,
    corruption_fraction: float = 0.40,
    artifact_types: Sequence[str] = ARTIFACT_TYPES,
    severity_tiers: Sequence[str] = SEVERITY_TIERS,
    seed: int = 42,
    train_feature_stds: np.ndarray | None = None,
    train_feature_means: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[ArtifactEvent]]:
    """Inject controlled artifacts directly into envelope-only feature matrices (e.g., HySER 2.0.0 MAV/RMS).

    Explicitly models how each physical corruption manifests on non-negative MAV/RMS envelope vectors:
      - `electrode_detachment`: subset of channels drops to ~0 (dead electrode block).
      - `powerline_hum`: uniform additive high-energy floor across all channels.
      - `motion_drift_burst`: severe impulsive burst across a large channel group.
      - `rail_clipping`: channels saturate/clamp to identical upper rail plateau.
      - `desync_freeze_dropout`: window duplicates/freezes a stale previous feature vector.
    """
    X = np.asarray(clean_features, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D (N, D) envelope matrix, got shape {X.shape}")
    N, D = X.shape
    rng = np.random.default_rng(int(seed))
    X_out = X.copy()
    labels = np.zeros(N, dtype=np.int64)
    w_types = ["clean"] * N
    w_sevs = ["none"] * N
    events: list[ArtifactEvent] = []

    f_std = (
        np.asarray(train_feature_stds, dtype=np.float64)
        if train_feature_stds is not None
        else np.maximum(np.std(X, axis=0), 1e-6)
    )
    f_mean = (
        np.asarray(train_feature_means, dtype=np.float64)
        if train_feature_means is not None
        else np.mean(X, axis=0)
    )
    f_std = np.where(f_std > 1e-8, f_std, 1.0)

    n_corrupt = int(round(N * float(np.clip(corruption_fraction, 0.0, 1.0))))
    corrupt_indices = sorted(int(i) for i in rng.choice(N, size=n_corrupt, replace=False)) if n_corrupt > 0 else []
    types_list = list(artifact_types)
    sevs_list = list(severity_tiers)

    for ev_idx, idx in enumerate(corrupt_indices):
        a_type = types_list[ev_idx % len(types_list)]
        sev = sevs_list[(ev_idx // len(types_list)) % len(sevs_list)]
        mult = SEVERITY_PARAMS[sev]["env_scale_mult"]
        frac = SEVERITY_PARAMS[sev]["detach_chan_frac"]
        row_clean = X[idx].copy()

        if a_type == "electrode_detachment":
            chans = _select_channels(D, max(0.15, frac), rng, min_ch=max(1, D // 16))
            X_out[idx, chans] = 0.0
        elif a_type == "powerline_hum":
            chans = list(range(D))
            X_out[idx] = row_clean + mult * 0.65 * f_std
        elif a_type == "motion_drift_burst":
            chans = _select_channels(D, max(0.25, frac * 1.5), rng, min_ch=max(1, D // 8))
            X_out[idx, chans] = row_clean[chans] + mult * 1.4 * f_std[chans]
        elif a_type == "rail_clipping":
            chans = _select_channels(D, max(0.30, frac * 1.5), rng, min_ch=max(1, D // 8))
            rail_val = f_mean[chans] + mult * 0.9 * f_std[chans]
            X_out[idx, chans] = rail_val
        else:  # desync_freeze_dropout (stale mismatched frame)
            chans = list(range(D))
            stale_offset = int(rng.integers(5, max(6, min(40, N))))
            stale_idx = (idx - stale_offset) % N
            X_out[idx] = X[stale_idx] + rng.normal(0.0, 0.05 * f_std, size=D)

        snr_db, dist_rms = _compute_snr_db(row_clean, X_out[idx])
        labels[idx] = 1
        w_types[idx] = a_type
        w_sevs[idx] = sev
        events.append(
            ArtifactEvent(
                event_id=ev_idx,
                window_idx=idx,
                artifact_type=a_type,
                severity_tier=sev,
                affected_channels=chans[:16],  # bounded list for concise logging
                start_idx=idx,
                end_idx=idx + 1,
                snr_db=float(snr_db),
                distortion_rms=float(dist_rms),
                annotation_source="controlled_synthetic_gt",
            )
        )

    return X_out, labels, w_types, w_sevs, events


def verify_injector_ground_truth(seed: int = 123) -> dict[str, Any]:
    """Verify exact ground-truth alignment, clean-region immutability, and determinism."""
    rng = np.random.default_rng(seed)
    W, T, C = 15, 250, 8
    fs = 1000.0
    t = np.arange(T, dtype=np.float64) / fs
    # Clean broadband synthetic EMG-like signal (50-250 Hz bandlimited Gaussian)
    sos = signal.butter(4, [25.0, 350.0], btype="bandpass", fs=fs, output="sos")
    clean = np.stack([signal.sosfilt(sos, rng.normal(0.0, 1.0, size=(T, C)), axis=0) for _ in range(W)], axis=0)
    clean_aux = rng.normal(0.0, 1.0, size=(W, 6))

    res1 = inject_artifact_batch(
        clean,
        fs=fs,
        corruption_fraction=0.67,
        seed=seed,
        clean_aux_windows=clean_aux,
        partial_span=True,
    )
    res2 = inject_artifact_batch(
        clean,
        fs=fs,
        corruption_fraction=0.67,
        seed=seed,
        clean_aux_windows=clean_aux,
        partial_span=True,
    )

    deterministic_exact = bool(
        np.array_equal(res1.corrupted_emg, res2.corrupted_emg)
        and np.array_equal(res1.sample_mask, res2.sample_mask)
        and np.array_equal(res1.window_labels, res2.window_labels)
    )

    # Verify bit-exact preservation of EVERY unmasked sample across all windows & channels
    unmasked_diff = float(np.max(np.abs(res1.corrupted_emg[~res1.sample_mask] - clean[~res1.sample_mask])))
    clean_regions_exact = unmasked_diff == 0.0

    # Verify every event's [start_idx, end_idx) & affected_channels match sample_mask
    event_alignment_exact = True
    for ev in res1.events:
        w = ev.window_idx
        if res1.window_labels[w] != 1:
            event_alignment_exact = False
        if res1.window_artifact_types[w] != ev.artifact_type:
            event_alignment_exact = False
        if not np.any(res1.sample_mask[w, ev.start_idx:ev.end_idx, ev.affected_channels]):
            event_alignment_exact = False
        # Outside event span must be False in mask
        if ev.start_idx > 0 and np.any(res1.sample_mask[w, :ev.start_idx, :]):
            event_alignment_exact = False
        if ev.end_idx < T and np.any(res1.sample_mask[w, ev.end_idx:, :]):
            event_alignment_exact = False

    # Verify all 5 artifact types were exercised
    seen_types = sorted(set(ev.artifact_type for ev in res1.events))
    all_5_types_present = set(seen_types) == set(ARTIFACT_TYPES)

    return {
        "passed": bool(
            deterministic_exact
            and clean_regions_exact
            and event_alignment_exact
            and all_5_types_present
        ),
        "deterministic_exact": deterministic_exact,
        "clean_regions_exact": clean_regions_exact,
        "max_unmasked_diff": unmasked_diff,
        "event_alignment_exact": event_alignment_exact,
        "all_5_types_present": all_5_types_present,
        "n_events": len(res1.events),
        "seen_types": seen_types,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_injector_ground_truth(), indent=2))
