"""Write $EMG_DATA_ROOT/actionsense/modality_availability.csv: which streams each wearables file has, and for how long.

Usage: EMG_DATA_ROOT="$HOME/Desktop/emg datasets" python scripts/actionsense_modality_availability.py
"""
import csv
import sys

from emgqlab.data.actionsense import actionsense_root, list_wearables_files, modality_availability

root = actionsense_root()
if root is None:
    sys.exit("set EMG_DATA_ROOT to the folder that contains actionsense/")
rows = []
for f in list_wearables_files(root):
    try:
        rows.append(modality_availability(f))
    except OSError as e:  # partially downloaded file
        rows.append({"subject": f.name.split("_")[-1][:3], "file": f.name, "error": str(e)[:80]})
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("subject", "file"), k))
out = root / "modality_availability.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(f"wrote {out} ({len(rows)} files)")
for r in rows:
    print(r["subject"], r["file"][:19], {k[:-8]: r[k] for k in r if k.endswith("_present")})
