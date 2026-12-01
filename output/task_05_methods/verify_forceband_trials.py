"""Verify a bounded training sample and its trial schema."""
from pathlib import Path
import numpy as np
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/forceband_train.hdf5';rec='2025-10-12-17-53-25'
r=a.forceband(p,rec,rec,modalities=('emg','force','imu','task_index','in_trial','timestamps','valid','imu_valid'))
t=a.forceband_trials(p,rec,count=1)
assert r['metadata']['sampling_rate_hz']==1000 and r['metadata']['source_attributes']['recording']==rec
assert {k:v.shape for k,v in r['modalities'].items()}=={'emg':(256,8),'force':(256,5),'imu':(256,10),'task_index':(256,),'in_trial':(256,),'timestamps':(256,),'valid':(256,),'imu_valid':(256,)}
assert t['signal'].shape==(1,4) and t['metadata']['validity_masks']['finite'].all() and t['signal'][0,0]==0
assert np.all(np.diff(r['modalities']['timestamps'])>0) and r['metadata']['source_attributes']['force_tared']
print('ForceBand training trial and aligned fields checked; force calibration remains approximate.')
