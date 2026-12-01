"""Merge all method results into the unified benchmark table and leaderboards.

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.benchmark.synthesis
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.benchmark.synthesis", run_name="__main__", alter_sys=True)
