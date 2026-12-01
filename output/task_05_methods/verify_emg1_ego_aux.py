from pathlib import Path
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/emg1_3ch-ego_extracted.hdf5';rec='20260929_egox-005_060356_c7c94f56'
for side in ('left','right'):
 for mod,n in (('emg',3),('imu_h',6),('ppg',2)):
  r=a.emg1(p,'3ch-ego/extracted',rec,rec,side=side,modality=mod);assert r['signal'].shape==(256,n) and r['metadata']['device_clock']['values'].shape==(256,)
for stream,n in (('imu_head',6),('imu_wrist_left',6),('imu_wrist_right',6),('odom',7)):
 r=a.emg1_ego_aux(p,rec,stream);assert r['signal'].shape==(256,n) and r['metadata']['validity_masks']['finite'].shape==(256,n)
r=a.emg1_ego_aux(p,rec,'head_left_frames');assert all(x.shape==(256,) for x in r['modalities'].values())
print('bilateral bands and five auxiliary training streams verified')
