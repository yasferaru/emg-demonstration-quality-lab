# Results

Detailed results behind the README. Every number here is recomputed from a
committed table by `scripts/check_claims.py`; [`CLAIMS.md`](CLAIMS.md) lists
the source file, row and column for each one.

**Conventions.**
- All numbers are on development splits (training subjects, or held-out
  development subjects/blocks) unless stated. HySER confirmation subjects 19–20
  and the evaluation reserve were never used.
- "X% lower MAE than B" means `100 × (B − X_mae) / B`. For F1 we report the
  difference in F1 points, not a percentage.
- "Naive baseline" is the better of the training-mean and training-median
  constant predictors (or the majority class for classification).
- ForceBand and Neuromotor targets are multi-output; their R² and Pearson r in
  the raw tables are pooled across outputs, so we report MAE only. emg2pose R²
  is reported per joint (see §2).

## Method families

| Code | One line |
|---|---|
| D1 | Signal-integrity features (flatlines, clipping, mains hum, dropouts) |
| D2 | Classic time-domain features (MAV, RMS, waveform length, zero crossings, …) |
| D3 | Spectral features (Welch power, median/mean frequency, band powers) |
| D4 | Spatial features across channels (covariance, CSP-style filters) |
| D5 | Classical models on D1–D4 features (ridge, SVR, trees, LDA, logistic, with causal lags) |
| D6 | Hill-type muscle-activation dynamics as features |
| D7 | Motor-unit-like sources from FastICA decomposition |
| L1 | Causal spectrogram transformer |
| L2 | Causal TCN and GRU/LSTM |
| L3 | Gated residual fusion: EMG backbone plus a gated auxiliary branch (RGB, glove, IMU) |
| L4 | Masked-reconstruction autoencoder (pretraining and anomaly scores) |
| L5 | Population model with small FiLM+LoRA adapter for few-shot personalisation |
| L6 | Conditional flow matching decoder with ensemble uncertainty |

All decoders are causal (no future samples) and fit their normalisers,
projections and calibrators on training folds only.

## 1. Cross-subject shift on HySER (why naive linear decoders fail)

HySER 2.0.0 high-density EMG, training subjects 01–08, development subjects
17–18 ("Dev"), force targets in uncalibrated volts.

- The unconditioned 512-feature Ridge (α = 10) has a training design condition
  number of 4,601.3 and effective rank 2.28. On Dev, 87.0% of windows have at
  least one feature beyond |z| = 10 (max |z| = 180.95), and its MAE is
  0.35257 V, about ten times the naive baseline (0.03500 V). This is a
  diagnostic failure, not a baseline.
- The extreme windows are not ADC clipping: 61 of 64 (95.3%) extreme-RMS
  channel-trials have under 5% of their energy near the rail.
- Train-only conditioning (z-clip at ±5 SD, then PCA keeping 95% variance)
  lowers the LOPO condition number from 4,831.2 to 16.4 and the LOPO MAE from
  0.08207 V to 0.04568 V. On Dev it gives 0.03549 V, no better than the naive
  baseline.
- Before any label is seen, distance from the training distribution predicts
  error: on HySER LOPO (8 folds pooled) the regularised Mahalanobis distance
  correlates with the unconditioned Ridge's error at r = 0.751, and windows in
  the top distance decile have 8.44× the mean error of the bottom half
  (10.41× with a kNN distance ratio).

## 2. Decoder benchmark

Lower MAE is better; higher macro-F1 is better. "Best D" and "Best L" are
zero-shot (no data from the evaluation subject). Source:
`results/methods/Unified_Benchmark_Master.csv`.

| Protocol | Naive baseline | Best D (D1–D7) | Best L (L1–L6) | Best L vs naive |
|---|---|---|---|---|
| HySER Dev (01–08 → 17–18), V | 0.03500 | 0.03039 (D6+D7 trees) | 0.02579 (L6) | 26.3% lower MAE |
| HySER LOPO (01–08), V | 0.05863 | 0.04353 (D5 SVR) | 0.03443 (L6) | 41.3% lower MAE |
| ForceBand (4 time blocks), sensor units | 54.459 | 30.446 (D5 lagged trees) | 21.853 (L6) | 59.9% lower MAE |
| emg2pose (4 time blocks, 20 joints), rad | **0.04318** | 0.04334 | 0.04469 (L2 TCN) | none beat the baseline |
| NinaPro DB5 (12 gestures), macro-F1 | 0.0145 | 0.8125 (D5 logistic) | 0.7123 (L4) | — |
| NinaPro DB2 (17 gestures), macro-F1 | 0.0078 | 0.8273 (D5 lagged LDA) | — | — |
| Neuromotor wrist (2 users), rad | **0.23541** | 0.23889 | 0.25145 (L5) | none beat the baseline |

HySER against the train-only conditioned Ridge (zClip5 + PCA95), the
strongest linear decoder: L6 is 27.3% lower on Dev (vs 0.03549 V) and 24.6%
lower on LOPO (vs 0.04568 V).

**emg2pose is a negative result.** No method beat the training median. The
pooled R² of about 0.93 in the raw tables is matched by a constant predictor
(the training median scores 0.935 pooled), because between-joint differences in
mean angle dominate the pooled variance. Computed per joint and averaged over
the 20 joints, R² is below zero for all 21 models (training median −0.530,
best model −0.483), and R² on window-to-window changes is at most −0.002.
Likely cause: the protocol uses 125 valid 250 ms windows from one clip
(about 31 per held-out block). Pose changes slowly relative to that, so each
held-out block differs from training mostly by a posture offset that about 94
training windows cannot predict. Source:
`results/methods/emg2pose_per_dof_metrics.csv`, produced by
`scripts/recompute_emg2pose_metrics.py`.

**Neuromotor wrist:** no zero-shot method beats the training mean. With 5
labelled trials from the target user, the L5 adapter reaches 0.07510 (68.1%
lower than the naive baseline).

## 3. Demonstration quality: detect, repair, quarantine

Five injected corruption types (electrode detachment, mains hum, motion drift
bursts, rail clipping, desync/freeze/dropout) at three severities. The quality
scorer combines D1, a shift/OOD score, D7, L4 and L6 signals, calibrated on an
inner training split. Source: `results/quality/`.

| Dataset | Held-out windows (corrupted) | Quality-scorer AUROC |
|---|---|---|
| NinaPro DB5 | 706 (353) | 0.964 |
| ForceBand | 359 (179) | 0.868 |
| HySER LOPO | 1980 (992) | 0.824 |
| HySER Dev | 990 (495) | 0.715 |
| EMG-1 8ch-mocap | 33 (16) | 1.000 |
| putEMG | 9 (5) | 1.000 |

The EMG-1 and putEMG rows are too small to mean much.

On unmodified recordings (no injected faults, no ground-truth labels), the
share of windows the scorer flags is 0.0% on putEMG, 2.0% on EMG-1 (right),
5.0% on Neuromotor wrist and 5.5% on NinaPro DB5, but 28.1% on ForceBand and
77.6% on HySER Dev, where it is reacting to the cross-subject shift in §1.

**Quarantine vs random abstention** (area under the risk–coverage curve, lower
is better): ForceBand 32.92 vs 37.98, NinaPro DB5 0.2556 vs 0.3463, HySER Dev
0.0160 vs 0.0172 (the L6 decoder's own uncertainty does better, 0.0135).

**Repair at full coverage** ("gap closed" = fraction of the clean→corrupted
gap recovered; defined in `reports/Quality_And_Artifacts_Summary.md`):
causal notch/band-pass closes 21.5% of the macro-F1 gap on NinaPro DB5;
spatial channel repair closes 60.9% of the MAE gap on HySER LOPO but makes
HySER Dev worse (−80.2%) and slightly hurts 8-channel ForceBand (−2.3%).

## 4. Multimodal fusion and sensor dropout

Source: `results/fusion/Modality_Ablations.csv`.

- **Isometric force (ForceBand):** RGB-only MAE 60.27, EMG-only 35.89,
  EMG+RGB gated residual 34.72.
- **Auxiliary sensor dropped** (glove/IMU or RGB replaced by missing values):
  early concatenation drops from 0.9374 to 0.1854 macro-F1 on DB5 and from
  0.8101 to 0.0818 on DB2, and ForceBand MAE rises from 36.71 to 57.78. The
  gated residual keeps 0.8049 on DB5, 0.6644 on DB2 and 35.12 on ForceBand,
  i.e. it falls back to roughly EMG-only performance (0.7868, 0.6605, 35.89).

## 5. Matched-budget data curation

Keep a fraction of the training pool, retrain, evaluate. Random is the mean of
5 seeds. Source: `results/curation/Data_Selection_Benchmark.csv`.

- **Pool with 40% corrupted recordings, 50% budget:** quality-only selection
  gives ForceBand MAE 30.14 vs 34.76 for random (13.3% lower); quality +
  diversity gives 32.08 (7.7% lower). On NinaPro DB5, quality + diversity
  reaches macro-F1 0.7939 vs 0.7689 for random (+0.025).
- **Class starvation:** ranking by quality alone keeps only 69% of DB5 gesture
  classes at a 10% budget in the clean pool (L4 reconstruction ranking keeps
  17%). Adding diversity raises this to 81%.
- **Clean pool:** random selection is hard to beat. On DB5 at 25% budget,
  random gets 0.7360 macro-F1 vs 0.5747 for quality + diversity; on ForceBand random has lower MAE than both
  quality-only and quality + diversity at the 10%, 25% and 50% budgets.

## 6. Tactile gloves and egocentric video

Full write-ups: [reports/actionsense_trimodal.md](../reports/actionsense_trimodal.md) and
[reports/tactile_video_generalization.md](../reports/tactile_video_generalization.md), where every number is
registered in [CLAIMS.md](CLAIMS.md).

- **EMG vs hand motion for contact (ActionSense, 5 subjects, leave-one-subject-out).** Detecting right-hand
  contact from EMG alone gives AUROC 0.886, against 0.773 from hand motion and 0.500 for the naive baseline;
  fusing EMG with hand motion reaches 0.901. EMG mostly reads the current grip rather than anticipating it:
  current glove pressure alone predicts contact 1.5 s ahead with AUROC 0.936.
- **Cross-glove tactile quality gate.** Same glove 0.840, zero-shot to a new glove 0.491, retrained on 40 clean
  windows of the new glove 0.755 (README finding 1).
- **Missing-EMG fusion.** Trained on ActionSense and evaluated where EMG does not exist (OpenTouch, EgoTouch),
  neither gated fusion nor early concatenation wins consistently; the sensor-dropout advantage in §4 does not
  carry over when the glove, camera and task change too.
- **Sync.** Hand motion precedes tactile contact on ActionSense; EgoTouch shows a systematic offset in the other
  direction that this audit cannot attribute.
- **Cross-dataset curation.** Episode quality scores find corrupted episodes, but curation does not improve a
  shared contact task trained on mixed datasets.

