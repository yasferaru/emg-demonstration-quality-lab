from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more';rec='20260929_egox-005_060356_c7c94f56'
files=[('emg1_ego_train_wrist_poses.h5','364182bf27f46b475166e93d613a3ac284796d4526140f2eacdabc8f3b63df84'),('emg1_ego_train_sensor_est.h5','01ddf1778f1393c44b796939a3d879042b5cdf2c04426b937728f1329fd907cd'),('emg1_ego_train_vendor.json','6f1f522bbd2664ea15ec6626b62d6c66645e88fe2a0b97132b9e4cdf85dd3893')]
for name,sha in files:assert hashlib.sha256((p/name).read_bytes()).hexdigest()==sha
r=a.emg1_ego_pose_est(p/files[0][0],rec);assert r['modalities']['optical_from_cap_translation_m_est'].shape==(256,2,3) and r['metadata']['validity_masks']['paired_emg_pose_valid'].shape==(256,2) and not r['metadata']['validated']
for side in ('left','right'):
 for mod in ('emg','imu_h','ppg'):
  r=a.emg1_ego_clock_est(p/files[1][0],rec,side,mod);assert r['signal'].shape==(256,) and not r['metadata']['validated']
r=a.emg1_vendor_segments(p/files[2][0],rec);assert len(r['segments'])==3 and r['metadata']['human_ground_truth'] is False
print('training clip estimated cap pose, retiming, and weak task segments checked')
