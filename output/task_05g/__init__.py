"""Task 05G — Learned Methods L1-L2 (Causal Spectrogram Transformer, TCN, RNN).

All models enforce strictly matched input privileges:
  - force_history = False
  - task_label_input = False
  - causal_only = True
  - zero_val_leakage = True
  - external_checkpoint_used = False (all weights trained from scratch on permitted splits)
"""
