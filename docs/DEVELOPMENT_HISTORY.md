# Development history

This repo was built in numbered stages by an agent-driven workflow. The stage
codes still appear in a few data values (the `task_id` column of
`results/methods/Unified_Benchmark_Master.csv` and `Protocol_Leaderboards.csv`)
and in the git history. This page maps them to what they are now.

The per-stage handoff notes, completion-gate ledgers, `verify_*` scripts and
other bookkeeping were removed from the working branch and are preserved
unchanged on the [`archive/dev-log`](../../tree/archive/dev-log) branch.

| Stage code | What it was | Code now | Results / reports now |
|---|---|---|---|
| 03 | Bounded HySER pilot | (not in repo) | referenced in `reports/Ridge_Reconciliation.md` |
| 04 | Original HySER diagnostics (frozen Ridge) | local data only (`$EMG_DATA_ROOT/task_04_diagnostics`) | `results/shift/Ridge_Reconciliation.csv` |
| 05A | Split validation and method-eligibility matrix | `emgqlab/data/split_validation.py` | `results/data_audit/Method_Eligibility_Matrix.csv`, `Split_Validation_Report.json` |
| 05B, 05B1, 05B3 | Dataset reader verification | `emgqlab/data/dataset_adapters.py`, `modality_adapters.py`, `adapter_contract.py` | `results/data_audit/Adapter_Compatibility_Matrix.csv`, `Real_Data_Reader_Verification.csv` |
| 05B2 | Timestamp / synchronisation audit | `emgqlab/data/timestamp_integrity.py`, `scripts/run_timestamp_diagnostics.py` | `results/data_audit/Timestamp_Integrity_Results.csv`, `Synchronization_Limitations.csv` |
| 05C | Cross-subject shift diagnostics and train-only conditioning | `emgqlab/diagnostics/` | `results/shift/` , `reports/Ridge_Reconciliation.md` |
| 05D | D1–D4 features (integrity, time-domain, spectral, spatial) | `emgqlab/methods/d1_*.py` … `d4_*.py` | `results/methods/D1_D4_*.csv` |
| 05E | D5 classical regressors / classifiers | `emgqlab/methods/d5_*.py`, `experiments/run_d5_benchmark.py` | `results/methods/D5_Classical_Benchmark.csv`, `reports/D5_Model_Comparison_Summary.md` |
| 05F | D6 biomechanics, D7 motor-unit decomposition | `emgqlab/methods/d6_*.py`, `d7_*.py` | `results/methods/D6_D7_*.csv`, `reports/D6_D7_Summary.md` |
| 05G | L1 spectrogram transformer, L2 TCN/RNN | `emgqlab/methods/l1_*.py`, `l2_*.py` | `results/methods/L1_L2_Benchmark.csv`, `reports/L1_L2_Summary.md` |
| 05H | L3 gated residual fusion, L4 masked reconstruction | `emgqlab/methods/l3_*.py`, `l4_*.py` | `results/methods/L3_L4_Benchmark.csv`, `reports/L3_L4_Summary.md` |
| 05I | L5 few-shot personalisation, L6 flow matching | `emgqlab/methods/l5_*.py`, `l6_*.py` | `results/methods/L5_L6_Benchmark.csv`, `reports/L5_L6_Summary.md` |
| 05J–05L ("closure") | Unified harness, schema, synthesis | `emgqlab/benchmark/` | `results/methods/Unified_Benchmark_Master.csv`, `Protocol_Leaderboards.csv`, `reports/Scientific_Report.md` |
| 06 | Artifact injection, quality scoring, repair, quarantine | `emgqlab/quality/`, `experiments/run_quality_benchmark.py` | `results/quality/`, `reports/Quality_And_Artifacts_Summary.md` |
| 07 | Modality ablations and sensor-dropout stress | `emgqlab/fusion/modality_ablation.py` | `results/fusion/Modality_Ablations.csv`, `reports/Modality_Ablation_Summary.md` |
| 08 | Matched-budget data curation | `emgqlab/curation/selection.py` | `results/curation/Data_Selection_Benchmark.csv`, `reports/Data_Selection_Summary.md` |
| 09 | Local Flask app | `app/` | — |

## Renamed identifiers

| Old | New |
|---|---|
| `Task06_Quality_TopK` (curation strategy) | `Quality_TopK` |
| `Task06_Quality_Plus_Diversity` (curation strategy) | `Quality_Plus_Diversity` |
| `OOD_05C_InDist_TopK` (curation strategy) | `OOD_InDist_TopK` |
| `Task_05_Unified_Benchmark_Master.csv` | `results/methods/Unified_Benchmark_Master.csv` |
| `Task_05_Protocol_Leaderboards.csv` | `results/methods/Protocol_Leaderboards.csv` |
| `Task_05_Comprehensive_Scientific_Report.md` | `reports/Scientific_Report.md` |
| `Task_06_Scientific_Summary.md` | `reports/Quality_And_Artifacts_Summary.md` |
| `Task_07_Modality_Ablations.csv` / `_Summary.md` | `results/fusion/Modality_Ablations.csv` / `reports/Modality_Ablation_Summary.md` |
| `Task_08_Data_Selection_Benchmark.csv` / `_Summary.md` | `results/curation/Data_Selection_Benchmark.csv` / `reports/Data_Selection_Summary.md` |
| `acquisition/current_scope.csv` | `results/data_audit/Acquisition_Scope.csv` |
| `test_task_05c.py` … `test_task_09.py` | `tests/test_shift_diagnostics.py` … `tests/test_app.py` |
| `run_task_06_benchmark.py` | `emgqlab/experiments/run_quality_benchmark.py` |
| `unified_benchmark_harness.py`, `schema_validator.py`, `run_unified_05k_synthesis.py` | `emgqlab/benchmark/harness.py`, `schema.py`, `synthesis.py` |
| `artifact_detector_suite.py`, `controlled_artifact_injector.py`, `artifact_intervention.py` | `emgqlab/quality/detectors.py`, `injector.py`, `intervention.py` |
| `modality_ablation_runner.py` | `emgqlab/fusion/modality_ablation.py` |
| `data_selection_benchmark.py` | `emgqlab/curation/selection.py` |
| `data_requirements.py` | `emgqlab/data/availability.py` |

Provenance strings written into some result CSVs (for example
`source_script` in `results/shift/Ridge_Reconciliation.csv`) still name the
original `output/task_*` paths, because that is where those files were when
the numbers were produced.
