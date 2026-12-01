"""Run the D5 classical regressor/classifier benchmark.

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.experiments.run_d5_benchmark
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.experiments.run_d5_benchmark", run_name="__main__", alter_sys=True)
