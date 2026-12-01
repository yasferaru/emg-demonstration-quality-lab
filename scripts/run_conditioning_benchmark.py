"""Train-only conditioning benchmark (z-clip, winsorizing, PCA/SVD, Huber) for linear decoders.

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.diagnostics.conditioning_benchmark
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.diagnostics.conditioning_benchmark", run_name="__main__", alter_sys=True)
