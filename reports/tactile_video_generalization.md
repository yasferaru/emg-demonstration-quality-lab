# Tactile + egocentric video across three gloves (ActionSense, OpenTouch, EgoTouch)

Code: `src/emgqlab/data/{opentouch,egotouch}.py`, `src/emgqlab/experiments/tactile_video.py`,
`src/emgqlab/quality/tactile.py`. Results: `results/generalization/`. Every number below is recomputed from
those tables by `scripts/check_claims.py` (see `docs/CLAIMS.md`).

## Data and splits

| | ActionSense | OpenTouch | EgoTouch |
|---|---|---|---|
| EMG | Myo, both arms | none | none |
| Tactile (native) | 32×32 thread matrix per hand | 16×16 FPC, right hand, 169 taxels used | 21×21 processed per hand (raw 16×16) |
| Canonical regions | no (layout undocumented) | yes, tip/proximal | yes, fingertip only (see below) |
| Video / motion | world-camera timestamps only; Xsens hand speed | egocentric RGB; hand pose (source not stated) | chest RGB; WiLoR vision hand pose |
| Episodes | 299 activity segments | 2,958 clips | 308 episodes (Workbench scene only) |
| Contact frames | 19.3% | 31.0% | 40.1% |
| Held-out unit | subject (5) | environment (7) | split.json train+val → test_seen |

`results/generalization/modality_availability.csv` has the full table. OpenTouch has no participant IDs, so
environments are the held-out unit; EgoTouch's test_unseen episodes are not in the released Workbench folder,
so only seen-task testing was possible.

## 1–2. Adapters and the common tactile schema

Each glove is mapped onto palm, thumb, index, middle, ring, little (+ tip / proximal where possible),
total pressure and contact on/off; native maps are kept. Three things were found by inspecting the data rather
than assumed:

- **OpenTouch finger identity comes from the MANO mesh.** The vendor's 2D layout drawing reads naturally as
  mirrored. Using the MANO vertices each taxel covers, the strips sit nearest the little, ring, middle and index
  fingertips and a compact cluster nearest the thumb tip. With that mapping the thumb is active in 91.2% of
  contact frames and the index in 88.9%, against 2.6% for the little finger.
- **EgoTouch's finger "proximal" blocks are not pressure.** They are constant down every column in every frame,
  i.e. one value per column painted as a block; with the file's `bend_max` field this indicates bend sensors.
  They are excluded, so EgoTouch fingers are fingertip-only. Palm cells are active in 94.2% of contact frames.
- **OpenTouch tactile agrees only weakly with the dataset's own contact timing.** No pressure definition
  separated the annotated onset-to-post windows well; the one used (summed |x − per-taxel training median|,
  chosen on training environments) gives F1 0.414 against those windows. OpenTouch "contact" here therefore
  means tactile activity, not verified contact.

## 3. Does a tactile quality gate transfer to a new glove?

Six glove faults (dead line, dead cluster, stuck/saturated taxels, crosstalk, baseline drift, dropout/freeze)
at three severities, injected into half of each glove's held-out windows (300 per glove). The detector uses
only within-window, scale-free features, so it can at least be applied to any grid.

| Setting | Mean AUROC over the 6 train→test directions | Range |
|---|---|---|
| Same glove (diagonal) | 0.840 | 0.784–0.927 |
| Zero-shot to a new glove | 0.491 | 0.259–0.734 |
| Source detector, rescaled on 40 clean windows of the new glove | 0.489 | 0.361–0.566 |
| Retrained on 40 clean windows of the new glove only | 0.755 | 0.689–0.881 |

**Answer: no.** A gate trained on one glove is at chance on another, and some directions are inverted (the new
glove's clean windows look more abnormal than its faulty ones). Re-standardising the features does not fix it.
What works is a short clean recording from the new glove: 40 clean windows bring it most of the way back.
Glove-specific faults differ in difficulty: a dead line on the thread matrix (ActionSense) is caught perfectly
(1.000), while a dead cluster on the FPC glove (OpenTouch) is barely caught (0.566) and OpenTouch stuck taxels
are missed (0.418), because many idle OpenTouch taxels already sit flat near the top of their range.

![Cross-glove AUROC](../docs/figures/generalization_crossglove.png)

## 4. Video ↔ touch sync

Per grasp (tactile contact onset after a quiet period), video-motion and hand-pose onsets were searched from
−1500 to +500 ms. Negative = motion first.

| Dataset, stream | Median lag (95% CI) |
|---|---|
| ActionSense, Xsens hand motion | −318 ms (−472 to −158) |
| OpenTouch, video motion | +67 ms (33 to 100) |
| OpenTouch, hand pose | +133 ms (100 to 167) |
| EgoTouch, video motion | +267 ms (217 to 267) |
| EgoTouch, hand pose | +367 ms (367 to 400) |

Flagged episodes (robust |z| > 3.5 of the lag): ActionSense 0 of 833 events, OpenTouch 31 of 2,918,
EgoTouch 339 of 2,107. **EgoTouch shows a systematic positive offset:** pose onsets come about a third of a
second after tactile onset, the opposite sign to ActionSense, where motion precedes touch as expected. This
audit cannot tell a stream desynchronisation from the detector picking up the lift after the grasp instead of
the reach; the EgoTouch pose median sits close to the +500 ms edge of the search window, which points to lift.

![Sync lags](../docs/figures/generalization_sync_lags.png)

## 5. What video misses

Contact and pressure at time t predicted from (a) video motion + hand pose up to t, (b) tactile history up to
t − 0.5 s, (c) both. Gradient-boosted trees, held-out environments / test split, naive baseline AUROC 0.500.

| | OpenTouch: video / tactile / both | EgoTouch: video / tactile / both |
|---|---|---|
| Contact AUROC, all frames | 0.793 / 0.854 / 0.924 | 0.740 / 0.918 / 0.930 |
| Static, low-motion frames | 0.749 / 0.855 / 0.921 | 0.630 / 0.914 / 0.924 |
| Hand occluded or not detected | 0.761 / 0.877 / 0.938 | 0.713 / 0.945 / 0.954 |
| Firm vs light grip, same object | 0.612 / 0.712 / 0.724 | 0.519 / 0.516 / 0.560 |
| Pressure MAE (log units; naive 0.726 / 0.689) | 0.533 / 0.484 / 0.335 | 0.558 / 0.317 / 0.300 |

Video alone does worst exactly where expected: when the hand is still (EgoTouch drops to 0.630), when it is
occluded, and above all at telling a firm grip from a light one on the same object, where it is close to
chance. This is the real-data counterpart of the ForceBand result that RGB cannot see isometric force. On
EgoTouch, tactile history cannot tell firm from light either; its processed grids appear to be normalised per
episode (each file stores its own `tactile_max`), which removes absolute force differences between episodes.

![What video misses](../docs/figures/generalization_video_misses.png)

## 6. Fusion when EMG is truly absent

Both models are trained on ActionSense (inputs: current tactile pressure and hand motion, plus EMG) to predict
contact 0.5 s ahead. The gated model is L3 with tactile + motion as its primary stream and EMG as the gated
auxiliary, so on OpenTouch and EgoTouch its EMG input is genuinely `None`; early concatenation gets zeros.

| Evaluation | Early concatenation | Gated (L3) | Persistence (contact now) |
|---|---|---|---|
| ActionSense, EMG present | 0.945 | 0.933 | 0.865 |
| ActionSense, EMG removed | 0.935 | 0.958 | 0.865 |
| OpenTouch, no EMG sensor | 0.740 | 0.819 | 0.756 |
| EgoTouch, no EMG sensor | 0.896 | 0.848 | 0.828 |

There is no consistent winner. With current tactile pressure as an input, EMG adds little for this target,
so removing it barely matters on ActionSense; across datasets the gated model is better on OpenTouch and worse
on EgoTouch. The graceful-degradation advantage seen with simulated sensor dropout ([RESULTS §4](../docs/RESULTS.md)) does not
reproduce here, where the missing modality is accompanied by a change of glove, camera and task.

![Missing-EMG fusion](../docs/figures/generalization_missing_emg.png)

## 7. Cross-dataset curation

Episode quality = mean of tactile quality (glove-agnostic detector fit on each glove's training windows),
video integrity (share of non-frozen frames; OpenTouch and EgoTouch only) and sync (episode not flagged
above), averaged over the parts available for that dataset. Shared task: contact from hand-motion / pose features only, trained on a mix of
datasets; in the corrupted pool 40% of training episodes get a tactile fault that corrupts their labels
(stuck → always contact, freeze → held label, dead cluster → never contact) plus frozen video.

- The episode score finds the corrupted episodes: AUROC 1.000 on ActionSense, 0.994 on OpenTouch and 0.875
  on EgoTouch. On OpenTouch that is carried by the video and sync parts; the tactile part alone gives 0.610.
- It does not improve the shared task. Motion-only contact prediction transfers poorly between datasets
  (held-out ActionSense: 0.293 with all clean data, below chance), and the label corruption barely hurts
  (training on all three datasets, OpenTouch test AUROC 0.781 clean vs 0.785 corrupted), so there is little
  for curation to fix. Full table: `results/generalization/curation.csv`.

## Limitations

- **Different gloves and calibrations:** a thread matrix in raw ADC, an FPC glove with a high resting level,
  and a processed, per-episode-normalised grid. Pressure is compared within a glove, never across.
- **Region maps are ours, not the authors':** OpenTouch is mesh-verified, EgoTouch template-based; ActionSense
  has none.
- **OpenTouch tactile agrees weakly with its contact annotations** (F1 0.414), so its contact labels are
  tactile activity.
- **EgoTouch: Workbench scene only** (9.64 of 88.51 GB), seen tasks only, finger bend blocks excluded.
- **No EMG in two of the three datasets;** ActionSense world video was not downloaded, so its "motion" is Xsens.
- **Licences are unclear:** OpenTouch states MIT for code only, EgoTouch states none, ActionSense names no data
  licence. Research use only; no data is in this repository.
