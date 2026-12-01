"""Read only selected previously inspected training recordings; no held-out evaluation."""
import pathlib,sys,json,csv,hashlib,numpy as np
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1];sys.path.insert(0,str(P));import modality_adapters as a
S=P/'reader_samples';T=S/'more'; rows=[]
def add(ds,branch,modality,path,shape,rec,provenance,notes):
 rows.append({'dataset':ds,'branch':branch,'modality':modality,'status':'VERIFIED_REAL_DATA','sample_path':str(path.relative_to(R)),'sample_shape':str(shape),'recording':rec,'provenance':provenance,'limitations':notes})
p=S/'forceband_train.hdf5';r=a.forceband(p,'2025-10-12-17-53-25','2025-10-12-17-53-25',modalities=('emg','imu','force','task_index'));assert r['modalities']['emg'].shape==(256,8) and r['modalities']['imu'].shape==(256,10) and r['modalities']['force'].shape==(256,5);assert r['metadata']['validity_masks']['imu_valid'].shape==(256,)
for k in ('imu','force','task_index'):add('forceband','dataset',k,p,r['modalities'][k].shape,'2025-10-12-17-53-25','source release SHA-256 verified earlier','Release-native values; identities, units and cross-device synchronization unknown; training target read for adapter verification')
p=S/'emg2pose.hdf5';import dataset_adapters as d
r=d.read_emg2pose(p,'recording-14_right','recording-14_right',count=256,include_target=True);assert r['target'].shape==(256,20);add('emg2pose','dataset','joint_angles',p,r['target'].shape,'recording-14_right','previously checked local hash','20 hand-angle fields; units, coordinate conventions and calibration need source-level verification')
for ds,member in [('ninapro_db2','S1_E1_A1.mat'),('ninapro_db5','s1/S1_E1_A1.mat')]:
 p=T/(ds+'.zip')
 for modality in ('acc','glove','stimulus','repetition'):
  r=a.ninapro(p,ds,member,modality);assert len(r['signal'])==256;assert r['metadata']['participant']=='1';add(ds,'dataset',modality,p,r['signal'].shape,member,'archive MD5 matched published deposit manifest','Row-aligned fields; sensor units, target semantics, temporal synchronization and exercise mapping require verification')
for branch,filename in [('3ch-ego/extracted','emg1_3ch-ego_extracted.hdf5'),('8ch-mocap/full','emg1_8ch-mocap_full.hdf5')]:
 p=T/filename;mods=['imu_h','ppg'] if branch.startswith('3ch') else ['imu','ppg','markers']
 for mod in mods:
  r=a.emg1(p,branch,'train sample','train sample',modality=mod);assert r['signal'].shape[0]==256 and r['metadata']['validity_masks'][mod].shape[0]==256;add('emg1',branch,mod,p,r['signal'].shape,'training sample','SHA-256 matches prior local training audit','Release-native units, exact physical calibration and cross-modal sync unknown')
p=T/'generic_neuromotor_wrist.hdf5';r=a.neuromotor(p,'wrist','wrist_user_022_dataset_000.hdf5','wrist_user_022_dataset_000.hdf5','22',modality='wrist_angles');assert r['signal'].shape==(256,2);add('generic_neuromotor','wrist','wrist_angles',p,r['signal'].shape,'wrist_user_022_dataset_000.hdf5','SHA-256 matched previous local audit','Source coordinates, units and held-out adaptation unknown')
with (P/'Additional_05B1_Verification.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Additional modality checks:',len(rows))
