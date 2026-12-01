"""Matched-budget data-curation benchmark (quality, diversity, random).

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.curation.selection
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.curation.selection", run_name="__main__", alter_sys=True)
