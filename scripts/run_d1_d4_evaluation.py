"""Run D1-D4 (signal integrity, time-domain, spectral, spatial features) across datasets.

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.experiments.run_d1_d4_evaluation
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.experiments.run_d1_d4_evaluation", run_name="__main__", alter_sys=True)
