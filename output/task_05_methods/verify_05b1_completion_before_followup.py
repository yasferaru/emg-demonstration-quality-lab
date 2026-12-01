"""Evidence gate for Task 05B.1; excluded sources are not counted as verified."""
import csv,json,pathlib,collections,datetime
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
with (P/'Adapter_Compatibility_Matrix.csv').open(newline='') as f:matrix=list(csv.DictReader(f))
with (P/'Real_Data_Reader_Verification.csv').open(newline='') as f:real=list(csv.DictReader(f))
branches={(x['dataset'],x['branch']):x for x in matrix if x['modality']=='branch overall'}
required={
 ('forceband','dataset'):{'EMG','imu','force','task_index','trial intervals and masks','RGB video'},
 ('ninapro_db2','dataset'):{'EMG','acc','glove','stimulus','restimulus','repetition','rerepetition','force','forcecal'},
 ('ninapro_db5','dataset'):{'EMG','acc','glove','stimulus','restimulus','repetition','rerepetition','exercise identity discrepancy'},
 ('emg2pose','dataset'):{'EMG','joint_angles','joint angle IK validity'},
 ('emg1','3ch-ego/extracted'):{'EMG','imu_h','ppg','right emg','right imu_h','right ppg','imu_head','imu_wrist_left','imu_wrist_right','odom','head_left_frames','optical cap pose estimates','estimated clock fits','weak vendor task segments'},
 ('emg1','3ch-ego/raw-mcap-video'):{'encoded_video_packet','left_emg','right_emg','left_imu','right_imu','left_ppg','right_ppg','wrist_left_video','wrist_right_video','head_right_video','head_depth','head_left_info','head_right_info','head_depth_info','tf_static','odom','tf','head_imu','wrist_right_info','wrist_right_camera_imu','wrist_left_info','wrist_left_camera_imu','right_host_clock','left_host_clock'},
 ('emg1','8ch-mocap/full'):{'EMG','imu','ppg','markers','observed marker identities and validity','fingertip proximity estimates','MCAP RGB video','stereo keypoint estimates'},
 ('emg1','8ch-mocap/wd-fusion-supplement'):{'estimated_pose'},
 ('reach_grasp','dataset'):{'EMG','64-channel HD-EMG','cyberglove','vicon','tactileglove'},
 ('grabmyo','dataset'):{'EMG','gesture identity and structural channels'},
 ('putemg','emg_gestures/data-hdf5'):{'EMG','gesture prompts and video-derived labels','recording identity and categories'},
 ('putemg','emg_force/data-hdf5'):{'EMG','force and trajectory named fields','recording identity and categories'},
 ('putemg','optional-visual/depth'):{'depth image'},('putemg','optional-visual/video-1080p'):{'RGB video'},('putemg','optional-visual/video-576p'):{'RGB video'},
 ('generic_neuromotor','wrist'):{'EMG','wrist_angles','stages'},('generic_neuromotor','discrete_gestures'):{'EMG','stages','prompts'},('generic_neuromotor','handwriting'):{'EMG','stages','prompts'},
 ('emg2qwerty','dataset'):{'left EMG','right EMG','keylogger events','prompt events'}}
for b in ('1dof_dataset','mvc_dataset','ndof_dataset','random_dataset'):required[('hyser',b)]={'EMG','force','preprocessed EMG'}
required[('hyser','pr_dataset')]={'EMG','gesture label','preprocessed EMG'}
fail=[]
for key,needed in required.items():
 if key not in branches or branches[key]['adapter_status']!='VERIFIED_REAL_DATA':fail.append('branch not verified: '+str(key))
 observed={x['modality'] for x in real if (x['dataset'],x['branch'])==key and x['status']=='VERIFIED_REAL_DATA'}
 if needed-observed:fail.append(f'{key} missing sample modalities: {sorted(needed-observed)}')
for x in real:
 if not (R/x['sample_path']).is_file():fail.append('missing sample '+x['sample_path'])
for key,x in branches.items():
 if x['adapter_status'] not in ('VERIFIED_REAL_DATA','BLOCKED_EXTERNAL','NOT_ACCESSED_TERMS_UNRESOLVED','NOT_APPLICABLE'):fail.append('unfinished branch '+str(key))
 if x['adapter_status']=='VERIFIED_REAL_DATA' and key not in required:fail.append('missing requirement definition '+str(key))
 if x['adapter_status'] in ('BLOCKED_EXTERNAL','NOT_ACCESSED_TERMS_UNRESOLVED'):
  details=[m for m in matrix if (m['dataset'],m['branch'])==key and m['adapter_status']=='NOT_VERIFIED_NO_PERMITTED_SAMPLE']
  if not details or any(not d['known_limitations'] or not d['provenance'] for d in details):fail.append('excluded modality evidence incomplete '+str(key))
reg=json.loads((P/'Task_05B1_Regression_Results.json').read_text());pres=json.loads((P/'Task_05B1_Preservation_Results.json').read_text());reserve=json.loads((P/'Future_Evaluation_Reserve_Manifest.json').read_text())
if any(x['exit_code']!=0 for x in reg['results']):fail.append('regression failure')
if len(reg['results'])<27 or 'Ran 57 tests' not in reg['results'][0]['stderr']:fail.append('regression suite incomplete')
if pres['task04_snapshot_count']!=637 or pres['task04_snapshot_mismatches'] or not pres['reserve_sha256_matches'] or pres['prior_training_sample_mismatches']:fail.append('preservation failure')
if not reserve.get('no_test_selection'):fail.append('reserve policy changed')
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Task 05B.1 executable work within stated access and no-reacquisition safeguards','required_branches':len(required),'real_data_verification_rows':len(real),'branch_status_counts':dict(collections.Counter(x['adapter_status'] for x in branches.values())),'regression_checks':len(reg['results']),'automated_tests':57,'failures':fail,'excluded_source_evidence':'Task_05B1_Excluded_Source_Evidence.md'}
(P/'Task_05B1_Completion_Gate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));raise SystemExit(bool(fail))
