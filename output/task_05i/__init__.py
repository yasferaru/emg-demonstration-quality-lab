"""Task 05I — Learned Methods L5-L6 (Causal Neuromotor Personalization & Force-Aware Flow Matching).

All models enforce strict scientific controls:
  - force_history = False
  - task_label_input = False
  - causal_only = True (downstream inference & evaluation)
  - zero_val_leakage = True (strict calibration/evaluation trial disjointness)
  - external_checkpoint_used = False (all weights trained from scratch on permitted splits)
"""
