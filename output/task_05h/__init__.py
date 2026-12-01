"""Task 05H — Learned Methods L3-L4 (Causal EMGFormer Residual Fusion & TinyMyo Masked Reconstruction).

All models enforce strict scientific controls:
  - force_history = False
  - task_label_input = False
  - causal_only = True (downstream inference & evaluation)
  - zero_val_leakage = True
  - external_checkpoint_used = False (all weights trained from scratch on permitted splits)
  - EgoEMG / Kaiwu access-blocker compliance (no external reacquisition)
"""
