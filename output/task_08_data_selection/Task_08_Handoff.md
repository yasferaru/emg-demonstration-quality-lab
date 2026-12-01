# Task 08 Handoff — Training-Data Selection Under Matched Budgets

**Status:** **COMPLETE (`Task 08 VERIFIED_COMPLETE`)** — Ready for **Task 09 (Scientifically Grounded Interactive Application)**.  
**Verified Interpreter:** `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3` (`Python 3.14.6`, `PyTorch 2.15.0`).  
**Total Verified Test Suite:** **`172 / 172` tests passing (`13 / 13` unittest suites)** — `168` existing tests (`05B`–`07`) + `4` new Task 08 tests.

---

## 1. Deliverables (`output/task_08_data_selection/`)

| File | Purpose |
|---|---|
| `data_selection_benchmark.py` | Matched-budget selection benchmark ($B \in \{10\%, 25\%, 50\%, 75\%, 100\%\}$) comparing 8 strategies (`Random_Uniform` 5-seed mean±std, `D1_Integrity_TopK`, `OOD_05C_InDist_TopK`, `D7_MotorUnit_Quality_TopK`, `L4_MaskedRecon_TopK`, `L6_FlowUncertainty_TopK`, `Task06_Quality_TopK`, `Task06_Quality_Plus_Diversity`) across both `clean_pool` and `corrupted_pool_40pct` on `ForceBand`, `NinaPro DB5`, `HySER Dev (01–08 -> 17–18)`, and `HySER LOPO (01–08)`. |
| `Task_08_Data_Selection_Benchmark.csv` | `290` aggregate rows with clean purity, group/class/subject coverage, downstream MAE/RMSE/`R²`/Macro-F1/Acc, and exact `improvement_vs_random_pct` (`causal_only=True`, `zero_val_leakage=True`). |
| `Task_08_Data_Selection_Summary.md` | Full matched-budget tables for corrupted & clean pools plus honest edge-case starvation audit. |
| `test_task_08.py`, `verify_completion.py`, `Completion_Gate.json` | Selection primitive tests, schema/purity/control tests, 13-suite completion gate, and pinned SHA-256 hashes. |

---

## 2. Key Scientific Findings (Including Honest Edge-Case Starvation Audit)

1. **Clear Gains Under Corrupted Waveform Demonstration Pools (`corrupted_pool_40pct`):**
   - **ForceBand (`50%` budget):** `Task06_Quality_TopK` achieves **`30.14` MAE (`+13.3%` vs Random `34.76`, `85.1%` clean purity)**, `OOD_05C` **`30.27` (`+12.9%`)**, `D1` **`30.37` (`+12.6%`)**, `Task06_Quality_Plus_Diversity` **`32.08` (`+7.7%`)**. At `25%` budget: `D1` `+6.2%`, `Task06_Quality_Plus_Diversity` `+3.9%`.
   - **NinaPro DB5 (`50%` budget):** `D7_MotorUnit_Quality_TopK` **`0.8116` Macro-F1 (`+5.6%` vs Random `0.7689`)**, `OOD_05C` **`0.8052` (`+4.7%`, `98.7%` purity)**, `L4` **`0.8044` (`+4.6%`)**, `Task06_Quality_Plus_Diversity` **`0.7939` (`+3.3%`, `100%` class coverage)**.
2. **Honest Edge-Case Starvation Audit on Clean & Cross-Subject Pools:**
   - **Tight-budget class/peak starvation (`25%`):** Pure anomaly/reconstruction filtering (`L4_MaskedRecon_TopK`) drops NinaPro DB5 `clean_pool` class coverage to **`33%`** (`-74.4%` F1 vs Random) and ForceBand `clean_pool` MAE by `-75.5%`. Adding greedy farthest-point diversity (`Task06_Quality_Plus_Diversity`) restores class coverage (`83% -> 97%` at `25%`, `100%` at `50%`, matching Random `-0.1%` on clean DB5) and achieves **`+11.5%` MAE gain (`0.0169 V` vs `0.0191 V` Random)** on HySER Dev `clean_pool` at `50%`!
   - **Envelope-only cross-subject HySER (`corrupted_pool_40pct`):** At `25%–50%`, amplitude-based envelope selectors (`D1`, `OOD_05C`, `L4`) reach `88%–91%` clean purity yet trail Random (`-15%` to `-43%`) because pruning high-amplitude envelope vectors discards genuine peak-force training examples; uncertainty-based `L6_FlowUncertainty_TopK` (`+1.2%` at `50%` Dev, `+0.5%` at `75%` LOPO) and `Task06_Quality_Plus_Diversity` (`+0.8%` at `75%` Dev) avoid discarding high-force tails.
3. **Zero Exposure & Full Preservation:** `637/637` Task 04 snapshots, `15/15` checked samples, reserve SHA-256, and all pinned `05C`–`07` artifacts verified unchanged.
