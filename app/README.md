# Running the Local Interactive sEMG Benchmark & Quality Workbench (app)

The application is 100% self-contained, local-only (zero external network/CDN calls, zero paid APIs), and built on the verified workspace Python (`3.14.6`) + `Flask 3.1.3`.

## One-Line Local Launch Command

From the repository root:

```bash
python3 output/task_09_app/app.py
```

Then open **`http://127.0.0.1:8059`** in any local browser. (Set `EMG_APP_PORT=8060` to use an alternate local port. When third-party raw dataset archives are not present locally—such as on a clean GitHub clone—the live inspector automatically runs in deterministic parametric synthetic sEMG demo mode with full quality-stage artifact injection, scoring, and causal repair.)

## Interactive Views Included
1. **Tab 1 — Scientific Overview & Reproducibility Ledger:** Live status of all stages, `Completion_Gate.json` test counts, SHA-256 preservation hashes (`637` original HySER diagnostics snapshots, `15` training samples, `Future_Evaluation_Reserve_Manifest.json`), matched-privilege controls, and external access blockers (`EgoEMG`, `Kaiwu Kitchen`, `DB6 eye/video`).
2. **Tab 2 — Live Quality & Artifact Inspector:** Inspect permitted recordings (`ForceBand`, `NinaPro DB5`, `emg2pose`, `putEMG`, `HySER Dev 17–18`), inject controlled quality-stage artifacts interactively, run live `DemonstrationQualityScorer` triage (`ACCEPT` / `REPAIR_INTERVENE` / `QUARANTINE_REJECT`), view waveform & Welch PSD overlays (Clean vs. Corrupted vs. quality-stage Causal Repaired), and export JSON annotations.
3. **Tab 3 — Cross-Method Benchmark Explorer (`D1`–`D7` & `L1`–`L6`):** Interactive filters & bar charts backed directly by `Unified_Benchmark_Master.csv` (`324` verified rows), separating zero-shot (`K=0`) from few-shot (`K>0`).
4. **Tab 4 — Modality Utility & Data-Selection Lab:** fusion-stage matched modality-utility stress matrix (`135` rows) and curation-stage matched-budget data-selection curves (`10% -> 100%`, toggling `corrupted_pool_40pct` vs. `clean_pool`).

## Headless Automated Verification

```bash
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3 output/task_09_app/verify_completion.py
```
