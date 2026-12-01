"""Reconcile the historical Ridge numbers on HySER (why unconditioned Ridge fails).

Needs the raw data described in emgqlab/paths.py (EMG_DATA_ROOT). Writes to results/ and reports/.
Equivalent to: python -m emgqlab.diagnostics.ridge_reconciliation
"""
import runpy

if __name__ == "__main__":
    runpy.run_module("emgqlab.diagnostics.ridge_reconciliation", run_name="__main__", alter_sys=True)
