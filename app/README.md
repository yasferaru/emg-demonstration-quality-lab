# Local app

A small Flask app (no network calls) for browsing the results and trying the quality scorer.

```bash
pip install -r requirements.txt   # from the repo root
python app/app.py                 # http://127.0.0.1:8059
```

Tabs:
1. **Overview**: committed result tables, controls, reserve-manifest hash, datasets that could not be accessed.
2. **Quality inspector**: pick a recording, inject a fault (detachment, mains hum, drift, clipping, dropout), see the quality score, the triage decision and the causal repair.
3. **Benchmark explorer**: filter `results/methods/Unified_Benchmark_Master.csv` (emg2pose R² shown per joint).
4. **Fusion and curation**: sensor-dropout results and matched-budget curation curves.
5. **Tri-modal**: pick a dataset (ActionSense with EMG; OpenTouch or EgoTouch, which have no EMG) and a window: EMG traces, tactile heatmaps, the matching egocentric frame, and a quality verdict (EMG + tactile scorer on ActionSense; tactile-only detector elsewhere).

Without raw datasets the inspector uses synthetic EMG (set `EMG_APP_FORCE_DEMO_MODE=1` to force this).
With `EMG_DATA_ROOT` set it reads the bounded training samples instead; HySER subjects 19–20 are always refused.

Tests: `python -m unittest tests/test_app.py`.
