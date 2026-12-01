"""Verify training take marker and derived proximity semantics."""
from pathlib import Path
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/emg1_8ch-mocap_full.hdf5';rec='OP-001/s003/01'
r=a.emg1(p,'8ch-mocap/full',rec,rec,participant='OP-001',session='s003',modality='markers');assert r['signal'].shape==(256,23,3) and len(r['metadata']['channel_metadata']['names'])==23 and r['metadata']['validity_masks']['markers'].shape==(256,23)
i=a.emg1(p,'8ch-mocap/full',rec,rec,modality='imu');assert i['metadata']['validity_masks']['accel_valid'].shape==(256,3) and i['metadata']['validity_masks']['gyro_valid'].shape==(256,3)
for finger in ('index','middle','ring','pinky'):
 v=a.emg1_proximity(p,rec,finger);assert all(x.shape==(256,) for x in v['modalities'].values());assert v['metadata']['timestamps']['available'] is False
print('train observed markers, sensor validity and derived proximity verified')
