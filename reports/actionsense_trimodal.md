# ActionSense tri-modal analysis: EMG + tactile gloves + egocentric timing

Code: `src/emgqlab/data/actionsense.py`, `src/emgqlab/quality/tactile.py`,
`src/emgqlab/experiments/actionsense_trimodal.py`. Results: `results/actionsense/`. Every number below is
recomputed from those tables by `scripts/check_claims.py` (see `docs/CLAIMS.md`).

## Setup

- **Subjects.** From `modality_availability.csv`, the files with both Myo armbands, both tactile gloves and at
  least 300 s of labelled activity covered by all four streams: 5 subjects (S00, S02, S03, S04, S05),
  8 recordings. S01 is excluded (22 s covered; the dataset page says its wearable data was lost after
  calibration). S06–S09 wore no tactile gloves. All 5 included subjects also have eye-tracker world-video
  timestamps; the videos themselves were not downloaded.
- **Streams, as recorded.** Myo EMG at 157.1–162.7 Hz (8 channels per arm, device-normalised int8 counts),
  tactile gloves at 5.86–6.15 Hz (32×32 per hand, raw ADC), Xsens at 60.0 Hz. Everything is aligned on the
  recorded host timestamps with a causal zero-order hold.
- **Evaluation.** Leave-one-subject-out (5 folds). Features use only samples up to the prediction time;
  scalers, thresholds, detectors and models are fit on the 4 training subjects. Naive baselines are reported
  next to every model.
- **"Video motion" is hand motion from Xsens.** World video was not downloaded, so motion onsets and the
  motion-only model use Xsens hand-segment speed instead of frame differencing.
- **Labels.** Contact = right-hand summed pressure above median + 6 MAD of the first 120 s of the same
  recording (only the past). Pressure target = log(1 + summed pressure above a per-taxel baseline).

## 1. Synchronisation audit

Around each detected right-hand grasp (tactile contact onset after ≥ 1 s without contact, inside a labelled
activity), EMG-burst and hand-motion onsets were searched in a window from −1500 ms to +500 ms.

- 442 grasp events; an EMG onset was found for 253, a hand-motion onset for 251.
- EMG onset minus tactile onset: median −27 ms, interquartile range −502 to 348 ms.
- Per-recording jitter (median absolute deviation of that lag) is 437 to 941 ms, several times the tactile
  frame period (about 167 ms). No recording passed the abnormal-lag/jitter flag (robust |z| > 3.5).

![Sync lags](../docs/figures/actionsense_sync_lags.png)

**Reading.** At this tactile rate and with these onset detectors, the lag distribution is too wide to
resolve a physiological EMG lead of tens of milliseconds. Points piled at +500 ms are hits on the edge of
the search window. The audit is useful as a screen for gross desynchronisation, not as a latency estimate.

## 2. Tactile artifacts

Five injected glove faults at three severities into half of the held-out subject's windows (2 s windows,
right hand). The tactile detector and the scorer's tactile branch are fit on training subjects only, with
inner out-of-fold calibration, exactly like the EMG artifact benchmark.

| Detector | Mean AUROC (15 artifact × severity cells) | ms / window |
|---|---|---|
| EMG-only quality scorer | 0.501 | 1.124 |
| Tactile detector | 0.896 | 0.105 |
| Quality scorer with tactile branch | 0.875 | 1.269 |

- Dead rows/columns: 1.000 at every severity. Stuck/saturated taxels: 0.986–0.990. Baseline drift: 0.928–0.983.
- Crosstalk is mostly missed: 0.540 (mild), 0.613 (moderate), 0.705 (severe).
- The EMG-only scorer is at chance, as expected: tactile faults are invisible to it, so the tactile branch is
  needed.

![Tactile artifact AUROC](../docs/figures/actionsense_tactile_auroc.png)

**Natural audit** (unmodified windows, `natural_unverified_candidate`, not ground truth): the detector flags
1.8% to 16.0% of windows per subject and hand, mostly as freeze/dropout. Part of that is likely timing: the
gloves log at about 6 Hz and windows are resampled onto a 6 Hz grid, so a late frame repeats.

## 3. EMG → touch

Predict, at each right-hand tactile frame during labelled activity, the summed grip pressure and whether
the hand is in contact (2,500 frames per held-out subject; contact rate 3.8% to 33.3%).

| Model | Contact AUROC | Grip-pressure MAE (log units, lower is better) |
|---|---|---|
| Naive (training mean / prior) | 0.500 | 0.487 |
| Hand motion only (Xsens, D5 ridge/logistic) | 0.773 | 0.491 |
| EMG, D5 ridge/logistic | 0.886 | 0.422 |
| EMG, L2 causal TCN | 0.873 | 0.457 |
| EMG + hand motion, L3 gated fusion | 0.901 | 0.376 |

- EMG beats hand motion for contact in all 5 held-out subjects.
- Hand motion alone is no better than the naive baseline for grip pressure (0.491 vs 0.487).

**Lead time.** Predicting contact at t + lead from features up to t, EMG AUROC goes from 0.886 at 0 ms to
0.863 at 1500 ms. That flatness is mostly persistence: reading the current tactile pressure predicts contact
1500 ms ahead with AUROC 0.936. Per event, the EMG classifier (threshold from training subjects, 10% false
positives on non-contact frames) is already above threshold before the tactile onset in 154 of 442 events,
by a median of 520 ms (IQR 200 to 1600 ms); hand motion does so in 93 events. Because tactile frames are
about 167 ms apart, onsets are only known to roughly ±83 ms.

![EMG lead curve](../docs/figures/actionsense_emg_lead.png)

## 4. Episode quality and curation

Episode quality = mean of EMG quality (EMG scorer), tactile quality (tactile detector) and a sync score.
Matched-budget curation (random over 5 seeds, quality only, quality + diversity) for activity recognition
on 17 activities shared by all 5 subjects (chance macro-F1 about 1/17 = 0.059).

- The episode quality score separates injected-corruption episodes from clean ones with AUROC 0.976.
  At a 10% budget in the 40%-corrupted pool, quality-only selection keeps 99% clean episodes vs 61% for random.
- That does not translate into better recognition: with all data, cross-subject macro-F1 is only 0.201 (clean
  pool) and 0.206 (corrupted pool), so the injected corruption barely hurts this weak recogniser.
- In the clean pool, random selection is best at a 10% budget (0.086 vs 0.051 for quality + diversity), and
  quality ranking keeps fewer activities (39% vs 58% of classes).

## Limitations

- **Few subjects:** 5, one kitchen, one session each; leave-one-subject-out folds have 4 training subjects.
- **Dry, low-rate EMG:** Myo armbands at 157.1–162.7 Hz with 8-bit counts, so most surface-EMG power (which extends well above half that rate) is lost.
- **Kitchen only;** activity labels are coarse (start/stop of e.g. "Peel a cucumber"), so grasp events come
  from the tactile threshold, not from labels.
- **Gloves may affect EMG and behaviour;** the dataset page says the gloves "could be improved and streamlined in the future to reduce their impact on task performance".
- **Tactile rate (~6 Hz)** limits every latency estimate; region features are disabled because the glove
  layout (which taxels are palm/thumb/fingers) is not documented upstream.
- **No world video downloaded;** "video motion" is Xsens hand speed. L3 inference uses a bounded causal
  context (up to 20 s), not the whole recording.
- All numbers are on these 5 subjects only; nothing here was tuned on a held-out test set because there is none.
