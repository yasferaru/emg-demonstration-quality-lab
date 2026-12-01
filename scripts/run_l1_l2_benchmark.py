"""Run the L1 (spectrogram transformer) and L2 (TCN/RNN) neural benchmark.

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.experiments.run_l1_l2_benchmark
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.experiments.run_l1_l2_benchmark", run_name="__main__", alter_sys=True)
