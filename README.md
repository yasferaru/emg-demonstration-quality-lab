# EMG Demonstration Quality Lab

[![tests](https://github.com/yasferaru/emg-demonstration-quality-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/yasferaru/emg-demonstration-quality-lab/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Tools and benchmarks for deciding which wearable-EMG demonstrations are good enough to train robot policies on, built and tested on public EMG datasets.

## Why

- Scaled wearable EMG collection for robot learning needs automatic quality gating: bad electrodes, mains hum and dropouts are common and silently corrupt training data.
- Multimodal rigs lose sensors mid-session, so fusion models have to keep working when one stream disappears.
- Video misses isometric force (pressing without visible motion); EMG sees it. And picking *which* recordings to train on matters as much as filtering bad ones.

## Three findings

**1. A tactile quality gate does not transfer to a new glove, but a short clean recording from the new glove fixes most of it.**
Across three different gloves (ActionSense thread matrix, OpenTouch FPC glove, EgoTouch pressure glove), a tactile fault detector reaches AUROC 0.840 on the glove it was trained on but 0.491 on a new glove, about chance. Retraining it on 40 clean windows from the new glove brings it back to 0.755. Every hardware change needs a short calibration recording.

![Cross-glove tactile fault detection](docs/figures/generalization_crossglove.png)

**2. Egocentric video misses grip force.**
On real egocentric datasets, telling a firm grip from a light one on the same object from video and hand pose alone is close to chance (AUROC 0.612 on OpenTouch, 0.519 on EgoTouch). When the hand is still, video-based contact detection drops to 0.749 and 0.630, while tactile history stays at 0.855 and 0.914. On ForceBand isometric presses, finger-force error from RGB video alone is 60.27 vs 35.89 from EMG.

![What video misses](docs/figures/generalization_video_misses.png)

**3. Filtering by quality alone starves rare classes; quality + diversity fixes coverage, but random is a strong baseline.**
On NinaPro DB5 gestures, keeping the top 10% of a clean pool by quality score keeps only 69% of gesture classes; adding a diversity term raises that to 81%. In a clean pool, random selection still wins at small budgets (macro-F1 0.7360 vs 0.5747 at 25%). Quality ranking pays off when the pool is dirty: with 40% corrupted recordings, it cuts ForceBand force MAE to 30.14 vs 34.76 for random at a 50% budget (13.3% lower).

![Curation across budgets](docs/figures/curation_budget.png)

Everything else (sensor-dropout fusion, EMG vs hand motion for contact on ActionSense, artifact detection, HySER decoding, sync audits, the negative results) is in [docs/RESULTS.md](docs/RESULTS.md) and the [reports](reports/).

## Quickstart in 60 seconds

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # also installs this repo's package (emgqlab)
python app/app.py                      # open http://127.0.0.1:8059
scripts/run_tests.sh                   # passed / skipped (needs data) / failed
python scripts/make_figures.py         # regenerates docs/figures from results/
python scripts/check_claims.py         # recomputes every number in this README
```

No dataset download is needed: the app falls back to synthetic EMG, and all tables in `results/` are committed.
174 tests run without datasets; 11 more run when the non-redistributable inputs are present (10 need raw datasets via `EMG_DATA_ROOT`, see `src/emgqlab/paths.py`; 1 needs the private evaluation-reserve manifest).
15 further checks only apply to the original development workspace and are always skipped here.

<!-- TODO: record the demo and save it as docs/figures/demo.gif -->
![Demo](docs/figures/demo.gif)

## How this maps to a wearable data pipeline

```mermaid
flowchart LR
    A[Ingest<br/>readers + split guards] --> B[Sync check<br/>timestamp audit]
    B --> C[Quality score<br/>D1 + OOD + L4 + L6]
    C -->|ok| E[Curate<br/>quality + diversity]
    C -->|fixable| D[Repair<br/>notch / spatial]
    C -->|bad| Q[Quarantine]
    D --> E
    E --> F[Train<br/>gated fusion decoders]
```

| Stage | Code | Results |
|---|---|---|
| Ingest | `src/emgqlab/data/` | `results/data_audit/` |
| Sync check | `src/emgqlab/data/timestamp_integrity.py` | `results/data_audit/Timestamp_Integrity_Results.csv` |
| Quality score, repair, quarantine | `src/emgqlab/quality/` | `results/quality/` |
| Curate | `src/emgqlab/curation/` | `results/curation/` |
| Train / decode | `src/emgqlab/methods/`, `src/emgqlab/fusion/` | `results/methods/`, `results/fusion/` |

## Limitations

- **Public datasets only.** No data from our own collection rig yet. Tactile-glove results come from ActionSense (5 subjects, ~6 Hz gloves, Myo EMG), OpenTouch and the EgoTouch Workbench scene (tactile + egocentric video, no EMG); see each report's limitations.
- **Negative result on emg2pose.** No method beat a constant training-median predictor on our emg2pose protocol (MAE 0.04318 vs 0.04334 for the best model). Its R² looked like 0.935 only because it was pooled across 20 joints; per joint it is −0.530 for the median and at best −0.483 across all 21 models. See [RESULTS §2](docs/RESULTS.md#2-decoder-benchmark).
- **Small subject counts.** HySER uses 8 training and 2 development subjects; NinaPro and ForceBand results come from one subject or recording split into blocks.
- **Development splits.** All numbers are on development splits unless stated. HySER subjects 19–20 and a held-out evaluation reserve were never touched.
- **Pooled multi-output metrics.** ForceBand and Neuromotor R²/Pearson r in the raw tables are pooled across outputs, like emg2pose was; we quote MAE for them.
- **Glove region maps are ours.** OpenTouch finger regions were set from the MANO mesh and EgoTouch regions from its hand template (finger bend blocks excluded); neither has been confirmed by the dataset authors, who have not yet been contacted. ActionSense has no documented layout.
- **Dataset licences are unclear** (ActionSense names no data licence, OpenTouch states MIT for code only, EgoTouch states none), so no data is redistributed here.
- The unconditioned linear decoder on HySER (MAE 0.35257 V vs 0.03500 V for the naive baseline) is reported as a failure mode, not as a baseline.

## More

- [docs/RESULTS.md](docs/RESULTS.md): full results and what D1–D7 / L1–L6 are
- [docs/CLAIMS.md](docs/CLAIMS.md): every number above, traced to its source row
- [reports/](reports/): detailed write-ups per method family and stage
- [docs/DEVELOPMENT_HISTORY.md](docs/DEVELOPMENT_HISTORY.md): how the old stage names map to this layout

No third-party dataset files are redistributed. Datasets used: HySER 2.0.0, ForceBand, NinaPro DB2/DB5/DB6–DB8, emg2pose, putEMG, GRABMyo, EMG-1, Meta Generic Neuromotor Interface; obtain them from their original sources under their licences ([results/data_audit/EMG_Dataset_Register.csv](results/data_audit/EMG_Dataset_Register.csv)).
