"""Reconcile every acquisition branch and registered modality with the adapter matrix."""
import csv,json,collections
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
reg=json.loads((R/'output/acquisition/register_copy.json').read_text())['datasets']; ids={x['id'] for x in reg}
with (R/'output/acquisition/current_scope.csv').open(newline='') as f:scope=list(csv.DictReader(f))
with (P/'Adapter_Compatibility_Matrix.csv').open(newline='') as f:matrix=list(csv.DictReader(f))
with (P/'Real_Data_Reader_Verification.csv').open(newline='') as f:real=list(csv.DictReader(f))
allowed={'VERIFIED_REAL_DATA','IMPLEMENTED_NOT_REAL_DATA_VERIFIED','BLOCKED_EXTERNAL','NOT_APPLICABLE'};errors=[]
if len(ids)!=16 or ids!={x['dataset_id'] for x in scope} or ids!={x['dataset'] for x in matrix}:errors.append('dataset ID mismatch across register, scope and matrix')
if ids!=set(json.loads((P/'Dataset_Encoding_Registry.json').read_text())['datasets']):errors.append('encoding registry dataset ID mismatch')
branch=[]
for s in scope:
 key=(s['dataset_id'],s['branch']);x=[r for r in matrix if (r['dataset'],r['branch'])==key and r['modality']=='branch overall'];mods=[r for r in matrix if (r['dataset'],r['branch'])==key and r['modality']!='branch overall'];rv=[r for r in real if (r['dataset'],r['branch'])==key]
 if len(x)!=1:errors.append('branch row absent or duplicated '+str(key));continue
 if x[0]['adapter_status'] not in allowed:errors.append('branch unclassified '+str(key))
 if x[0]['adapter_status']=='VERIFIED_REAL_DATA' and not rv:errors.append('verified branch lacks representative data '+str(key))
 if x[0]['adapter_status']=='BLOCKED_EXTERNAL' and not x[0]['external_blockers']:errors.append('blocked branch lacks evidence '+str(key))
 branch.append({'dataset':key[0],'branch':key[1],'acquisition_decision':s['decision'],'matrix_branch_status':x[0]['adapter_status'],'representative_verification_rows':len(rv),'modality_status_counts':json.dumps(dict(collections.Counter(r['adapter_status'] for r in mods)),sort_keys=True),'limitation':x[0]['known_limitations'],'note':'Aggregate status indicates representative evidence, not exhaustive modality or corpus coverage; inspect blocked children.'})
if {(r['dataset'],r['branch']) for r in matrix}!={(s['dataset_id'],s['branch']) for s in scope}:errors.append('scope and matrix branch sets differ')
with (P/'final_audit/Branch_Reconciliation.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(branch[0]));w.writeheader();w.writerows(branch)
# One entry per modality exactly as listed in the acquisition register. Referenced matrix
# entries preserve branch, signal/target distinction and source-specific limitations.
M={
'forceband':[[('dataset','EMG')],[('dataset','imu')],[('dataset','force')],[('dataset','RGB video')]],
'egoemg':[[('dataset','bilateral EMG')],[('dataset','IMU')],[('dataset','RGB video')],[('dataset','hand/pose estimates')],[('dataset','object and task annotations')]],
'ninapro_db2':[[('dataset','EMG')],[('dataset','acc')],[('dataset','glove')],[('dataset','force')]],
'ninapro_db5':[[('dataset','EMG')],[('dataset','acc')]],
'ninapro_db6':[[('dataset','emg')],[('dataset','acc')],[('dataset','object'),('dataset','reobject')]],
'ninapro_db7':[[('dataset','emg')],[('dataset','acc')],[('dataset','gyro')],[('dataset','mag')],[('dataset','glove')]],
'ninapro_db8':[[('dataset','emg')],[('dataset','acc'),('dataset','gyro'),('dataset','mag')],[('dataset','glove')]],
'hyser':[[('1dof_dataset','EMG'),('mvc_dataset','EMG'),('ndof_dataset','EMG'),('pr_dataset','EMG'),('random_dataset','EMG')],[(b,'force') for b in ('1dof_dataset','mvc_dataset','ndof_dataset','random_dataset')]],
'emg2pose':[[('dataset','EMG')],[('dataset','joint_angles'),('dataset','joint angle IK validity')]],
'emg1':[[('3ch-ego/extracted','EMG'),('3ch-ego/extracted','right emg'),('3ch-ego/raw-mcap-video','left_emg'),('3ch-ego/raw-mcap-video','right_emg'),('8ch-mocap/full','EMG')],[('3ch-ego/extracted','imu_h'),('8ch-mocap/full','imu')],[('3ch-ego/extracted','ppg'),('8ch-mocap/full','ppg')],[('3ch-ego/raw-mcap-video','encoded_video_packet'),('8ch-mocap/full','MCAP RGB video')],[('8ch-mocap/full','markers')],[('3ch-ego/extracted','source-derived QC metadata'),('8ch-mocap/full','source-derived QC metadata')]],
'reach_grasp':[[('dataset','EMG'),('dataset','64-channel HD-EMG')],[('dataset','cyberglove'),('dataset','vicon')],[('dataset','tactileglove')]],
'grabmyo':[[('dataset','EMG'),('dataset','gesture identity and structural channels')]],
'putemg':[[('emg_gestures/data-hdf5','EMG'),('emg_force/data-hdf5','EMG')],[('optional-visual/depth','depth image'),('optional-visual/video-1080p','RGB video'),('optional-visual/video-576p','RGB video')],[('emg_force/data-hdf5','force and trajectory named fields')]],
'kaiwu_kitchen':[[('dataset','EMG')],[('dataset','tactile')],[('dataset','RGB/depth video')],[('dataset','body/hand motion')],[('dataset','audio')],[('dataset','gaze')]],
'generic_neuromotor':[[('wrist','EMG'),('discrete_gestures','EMG'),('handwriting','EMG')],[('wrist','wrist_angles'),('discrete_gestures','prompts'),('handwriting','prompts')]],
'emg2qwerty':[[('dataset','left EMG'),('dataset','right EMG')],[('dataset','keylogger events')],[('dataset','prompt events')]]}
modality=[]
for d in reg:
 ds=d['id'];pairs=M[ds]
 if len(pairs)!=len(d['modalities']):errors.append('registered modality mapping count mismatch '+ds);continue
 for name,entries in zip(d['modalities'],pairs):
  refs=[]
  for branchname,mod in entries:
   rr=[r for r in matrix if r['dataset']==ds and r['branch']==branchname and r['modality']==mod]
   if not rr:errors.append('registered modality missing matrix reference '+str((ds,name,branchname,mod)));continue
   refs.append({'branch':branchname,'modality':mod,'statuses':sorted(set(r['adapter_status'] for r in rr))})
  modality.append({'dataset':ds,'registered_modality':name,'matrix_references':json.dumps(refs,sort_keys=True),'interpretation':'Representative records only; see each referenced row for scope, uncertainty and blocker.'})
with (P/'final_audit/Registered_Modality_Reconciliation.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(modality[0]));w.writeheader();w.writerows(modality)
summary={'datasets':len(ids),'registered_branches':len(scope),'reconciled_branches':len(branch),'registered_modality_rows':len(modality),'matrix_status_counts':dict(collections.Counter(r['adapter_status'] for r in matrix)),'branch_status_counts':dict(collections.Counter(r['matrix_branch_status'] for r in branch)),'errors':errors}
(P/'final_audit/Acquisition_Reconciliation.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2));raise SystemExit(bool(errors))
