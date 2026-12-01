"""Modality-utility and sensor-dropout fusion benchmark (EMG vs RGB/glove/IMU).

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.fusion.modality_ablation
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.fusion.modality_ablation", run_name="__main__", alter_sys=True)
