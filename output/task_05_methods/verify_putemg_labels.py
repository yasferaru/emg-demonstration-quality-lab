from pathlib import Path
import hashlib,numpy as np
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/putemg_gestures.hdf5';h=hashlib.sha256()
with p.open('rb') as f:
 for x in iter(lambda:f.read(1048576),b''):h.update(x)
assert h.hexdigest()=='1b782ff146d5fa6683f144b0a6a97987c5d16a92b788af0d53540f7c35a9ec34'
for start in (0,50000):
 r=a.putemg_gesture_labels(p,'emg_gestures-03-sequential-2018-05-11-11-10-50-475','03',start=start);assert all(v.shape==(256,) for v in r['labels'].values());assert not r['metadata']['target_availability']['independent_ground_truth'];print(start,'usable',r['metadata']['validity_masks']['processed_label_usable'].sum(),'prompt',np.unique(r['labels']['TRAJ_1']))
