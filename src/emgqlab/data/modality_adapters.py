"""Training-sample modality readers; all intervals are bounded, all provenance explicit."""
from pathlib import Path
import numpy as np
from emgqlab.data import dataset_adapters as base

def _window(start,count):base.bounds(start,count);return slice(start,start+count)
def forceband(path,recording,parent,participant=None,session=None,start=0,count=256,modalities=('emg',)):
 import h5py
 sl=_window(start,count);m=base.meta('forceband',recording,parent,participant,session,path);out={};masks={};
 with h5py.File(path) as f:
  g=f['forceband/timeseries'];allowed={'emg','imu','force','timestamps','valid','imu_valid','in_trial','task_index'}
  source_recording=f.attrs.get('recording')
  if source_recording is not None and str(source_recording)!=recording:raise ValueError('recording identity mismatch')
  for name in modalities:
   if name not in allowed or name not in g:raise ValueError('unsupported or unavailable modality: '+name)
   out[name]=np.asarray(g[name][sl]);
  if any(name in modalities for name in ('emg','force')):masks['valid']=np.asarray(g['valid'][sl],dtype=bool)
  if 'imu' in modalities:masks['imu_valid']=np.asarray(g['imu_valid'][sl],dtype=bool)
  m.update(modality_availability=[x for x in ('emg','imu','force') if x in g],raw_digital_representation='float32 release arrays; original ADC unknown',stored_quantization='float storage, original ADC unspecified',physical_conversion='force sensor units; source reports division by 18 as approximate newtons; no independent calibration',units={'emg':'unspecified release values','force':'sensor units','imu':['quaternion xyzw','rad/s','m/s²']},sampling_rate_hz=float(f.attrs['sample_rate_hz']) if 'sample_rate_hz' in f.attrs else None,channel_metadata={'emg':'8 stored channels','force':['thumb','index','middle','ring','pinky'],'imu':['qx','qy','qz','qw','gyro_0','gyro_1','gyro_2','accel_0','accel_1','accel_2']},timestamps={'available':'timestamps' in g,'values':np.asarray(g['timestamps'][sl]),'units':'seconds from segment start'},validity_masks=masks,target_availability={'force':'force' in g,'task_index':'task_index' in g},electrode_configuration='8-channel band; anatomical placement unknown',source_attributes={'recording':str(source_recording) if source_recording is not None else None,'force_tared':bool(f.attrs['force_tared']) if 'force_tared' in f.attrs else None,'has_video':bool(f.attrs['has_video']) if 'has_video' in f.attrs else None})
  m['duration_seconds']=float(len(g['emg'])/m['sampling_rate_hz']) if m['sampling_rate_hz'] else None
 m['validity_semantics']='valid is a joint EMG/force availability annotation, not independently verified clean EMG; imu_valid is separate'
 return {'metadata':m,'modalities':out}

def forceband_trials(path,recording,start=0,count=256):
 """Return bounded trial table; task index -1 applies to between-trial samples."""
 import h5py
 sl=_window(start,count)
 with h5py.File(path) as f:
  if 'recording' in f.attrs and str(f.attrs['recording'])!=recording:raise ValueError('recording identity mismatch')
  ds=f['forceband/trials']; columns=ds.attrs.get('columns','')
  if isinstance(columns,bytes):columns=columns.decode()
  if columns!='task_index,trial_in_task,start_s,end_s' or ds.ndim!=2 or ds.shape[1]!=4:raise ValueError('unexpected trial schema')
  a=np.asarray(ds[sl]);
 return {'signal':a,'metadata':{'recording':recording,'columns':columns.split(','),'units':['task ID','trial index','seconds from segment start','seconds from segment start'],'validity_masks':{'finite':np.isfinite(a)},'semantics':'trial intervals; task index -1 between trials'}}

def emg1(path,branch,recording,parent,participant=None,session=None,start=0,count=256,modality='emg',side='left'):
 import h5py
 sl=_window(start,count);m=base.meta('emg1',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  if branch=='3ch-ego/extracted':
   if side not in ('left','right') or modality not in ('emg','imu_h','ppg'):raise ValueError('unsupported side or modality')
   group=f[f'bands/{side}/{modality}'];data=np.asarray(group['v'][sl]);ts=np.asarray(group['t_host_ns'][sl]);mask=np.isfinite(data);tsunit='host nanoseconds, origin unknown'; available=['bilateral emg','bilateral imu_h','bilateral ppg']
  elif branch=='8ch-mocap/full':
   if modality in ('emg','imu','ppg'):
    group=f[modality];data=np.asarray(group['data'][sl]);ts=np.asarray(group['t_ns'][sl]);mask=np.asarray(group['finite'][sl],bool)&np.isfinite(data)
   elif modality=='markers':
    group=f['markers'];data=np.asarray(group['observed'][sl]);ts=np.asarray(group['t_ns'][sl]);mask=(np.asarray(group['missing'][sl])==0)&np.isfinite(data).all(axis=-1)
   else:raise ValueError('unsupported modality')
   tsunit='nanoseconds; clock origin unknown';available=['emg','imu','ppg','observed markers','camera metadata']
  else:raise ValueError('unrecognized branch')
  units='unknown';rate=None;channel={'shape_after_sample_axis':data.shape[1:],'channel_order':'stored order; anatomy unknown'};masks={modality:mask}
  if branch=='8ch-mocap/full':
   if modality=='markers':
    units='metres';rate=120.0;channel={'names':[x.decode() if isinstance(x,bytes) else str(x) for x in group['labels'][:]],'coordinates':['x','y','z'],'anatomical_mapping':'unconfirmed'};masks['source_missing']=np.asarray(group['missing'][sl],bool)
   elif modality=='emg':units='ADC counts / 2^23';rate=2000.0
   elif modality=='imu':units='vendor raw acceleration xyz, gyroscope xyz; physical scaling unverified';masks['accel_valid']=np.asarray(group['accel_valid'][sl],bool);masks['gyro_valid']=np.asarray(group['gyro_valid'][sl],bool)
   elif modality=='ppg':units='vendor raw PPG counts'
   tsunit='host performance epoch, exact int64 nanosecond offsets'
  elif branch=='3ch-ego/extracted':
   units={'emg':'vendor amplitude units; physical scaling unavailable','imu_h':'acceleration xyz in g; angular velocity xyz in degrees/s','ppg':'microvolts, two optical channels'}[modality]
   channel={'shape_after_sample_axis':data.shape[1:],'channel_order':'accel xyz, gyro xyz' if modality=='imu_h' else 'source stored order','side':side}
   m['device_clock']={'values':np.asarray(group['t_dev'][sl]),'units':'device ticks, nominal microseconds'}
   m['packet_sequence']=np.asarray(group['pkg_seq'][sl])
   m['sample_index_in_packet']=np.asarray(group['i'][sl]) if 'i' in group else None
   m['host_timestamp_kind_attribute']=str(group.attrs.get('timestamp_kind','unknown'))
   m['clock_semantics_note']='Source documentation labels t_host_ns recorder host timestamps; selected file attribute describes estimated device-to-host time; see timestamp semantics registry.'
  m.update(modality_availability=available,raw_digital_representation=str(data.dtype),stored_quantization='release values; hardware ADC unknown',physical_conversion='native release values; verify calibration',units=units,sampling_rate_hz=rate,channel_metadata=channel,electrode_configuration='unknown except documented channel count',timestamps={'values':ts,'units':tsunit},validity_masks=masks,target_availability={'markers':branch=='8ch-mocap/full'})
 return {'metadata':m,'signal':data}

def emg1_ego_aux(path,recording,stream,start=0,count=256):
 """Read extracted camera IMU, odometry or head-camera frame timing."""
 import h5py
 if stream not in ('imu_head','imu_wrist_left','imu_wrist_right','odom','head_left_frames'):raise ValueError('unknown auxiliary stream')
 sl=_window(start,count)
 with h5py.File(path) as f:
  g=f[stream]
  if stream=='head_left_frames':
   out={'log_time_ns':np.asarray(g['log_time'][sl]),'stamp_ns':np.asarray(g['stamp'][sl])};return {'modalities':out,'metadata':{'recording':recording,'stream':stream,'units':'nanoseconds','validity_masks':None,'semantics':'frame timing metadata; frame images are not in this file; source stamps can slip'}}
  data=np.asarray(g['v'][sl]);ts=np.asarray(g['t_ns'][sl]);frames=None
  if stream=='odom':frames=[x.decode() if isinstance(x,bytes) else str(x) for x in g['frames'][:]]
  return {'signal':data,'metadata':{'recording':recording,'stream':stream,'channel_order':('translation xyz, quaternion xyzw' if stream=='odom' else 'gyro xyz, acceleration xyz'),'units':('metres, quaternion' if stream=='odom' else 'rad/s, m/s²'),'timestamps':{'values':ts,'units':'nanoseconds; extracted values may be rounded'},'validity_masks':{'finite':np.isfinite(data)},'coordinate_frames':frames,'semantics':'source odometry estimate' if stream=='odom' else 'camera IMU observations'}}

def emg1_proximity(path,recording,finger,start=0,count=256):
 """Read source-derived fingertip proximity, not measured contact force."""
 import h5py
 if finger not in ('index','middle','ring','pinky'):raise ValueError('unknown finger')
 sl=_window(start,count)
 with h5py.File(path) as f:
  g=f['derived/proximity_est/'+finger];out={k:np.asarray(g[k][sl]) for k in ('distance_m','within_20mm','within_30mm','contact_est')}
 return {'modalities':out,'metadata':{'recording':recording,'finger':finger,'units':{'distance_m':'metres'},'timestamps':{'available':False,'reason':'source schema does not specify clock for proximity arrays'},'validity_masks':{'distance_finite':np.isfinite(out['distance_m'])},'target_semantics':'derived fingertip proximity estimates, not independent contact or force measurements'}}

def ninapro(path,dataset,member,modality,start=0,count=256,max_member_bytes=256*1024*1024):
 import zipfile,re
 from scipy.io import loadmat
 if dataset not in ('ninapro_db2','ninapro_db5') or modality not in ('emg','acc','glove','stimulus','restimulus','repetition','rerepetition','force','activation','inclin'):raise ValueError('unknown modality')
 sl=_window(start,count);p=Path(path)
 with zipfile.ZipFile(p) as z:
  inf=z.getinfo(member)
  if inf.file_size>max_member_bytes:raise ValueError('MAT member exceeds configured size cap')
  with z.open(inf) as f:d=loadmat(f,variable_names=[modality,'subject','exercise','frequency'])
  if modality not in d:raise ValueError('requested variable absent from this exercise')
  a=np.asarray(d[modality]); a=a[sl];subject=int(np.asarray(d['subject']).ravel()[0]);exercise=int(np.asarray(d['exercise']).ravel()[0]);frequency=np.asarray(d.get('frequency',[])).ravel()
 match=re.search(r'(?:^|_)E(\d+)(?:_|\.)',Path(member).name,re.IGNORECASE);filename_exercise=int(match.group(1)) if match else None
 m=base.meta(dataset,member,member,str(subject),None,p);m['provenance'].update(member=member,member_crc32=hex(inf.CRC));m.update(modality_availability=[modality],raw_digital_representation=str(a.dtype),stored_quantization='MAT release encoding; original ADC unknown',physical_conversion='stored values; units/scales not independently verified',units='uncalibrated sensor values' if modality=='glove' else 'unknown',sampling_rate_hz=float(frequency[0]) if frequency.size==1 else (2000.0 if dataset=='ninapro_db2' else 200.0),channel_metadata={'shape_after_sample_axis':a.shape[1:],'order':'stored order'},electrode_configuration='unknown',timestamps={'available':False,'basis':'implicit row index'},validity_masks={modality:np.isfinite(a)},target_availability={'gesture':'stimulus/restimulus','exercise':exercise},exercise_identity={'member_name_exercise':filename_exercise,'internal_exercise':exercise,'mismatch':filename_exercise is not None and filename_exercise!=exercise,'resolution':'preserve both; no semantic reconciliation inferred'})
 return {'metadata':m,'signal':a}

def ninapro_db2_forcecal(path,member,max_member_bytes=256*1024*1024):
 """Read six min/max calibration pairs in DB2 exercise 3, without unit inference."""
 import zipfile
 from scipy.io import loadmat
 with zipfile.ZipFile(path) as z:
  info=z.getinfo(member)
  if info.file_size>max_member_bytes:raise ValueError('MAT member exceeds configured size cap')
  with z.open(info) as f:d=loadmat(f,variable_names=['forcecal','subject','exercise'])
  if 'forcecal' not in d or np.asarray(d['forcecal']).shape!=(2,6):raise ValueError('force calibration unavailable or unexpected shape')
  return {'signal':np.asarray(d['forcecal']),'metadata':{'dataset':'ninapro_db2','participant':int(d['subject'].ravel()[0]),'exercise':int(d['exercise'].ravel()[0]),'semantics':'source min and max values for six force sensors; physical units not independently established','validity_masks':{'finite':np.isfinite(d['forcecal'])},'member_crc32':hex(info.CRC)}}

def neuromotor(path,branch,recording,parent,participant=None,session=None,start=0,count=256,modality='emg'):
 import h5py
 if branch not in ('wrist','discrete_gestures','handwriting'):raise ValueError('invalid branch')
 sl=_window(start,count);m=base.meta('generic_neuromotor',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  ds=f['data']; names=ds.dtype.names
  task=ds.attrs.get('task')
  if task is not None and task!=branch:raise ValueError('source task does not match branch')
  if modality not in names or modality=='time':raise ValueError('field unavailable or needs a source-specific decoder')
  a=np.asarray(ds.fields(modality)[sl]);t=np.asarray(ds.fields('time')[sl]);m.update(modality_availability=list(names),raw_digital_representation=str(a.dtype),stored_quantization='release float values; original ADC unknown',physical_conversion='release native, original hardware scaling unknown',units={'emg':'volts','wrist_angles':'radians'}.get(modality),sampling_rate_hz=2000.0,channel_metadata={'shape_after_sample_axis':a.shape[1:],'order':(['extension positive / flexion negative','radial positive / ulnar negative'] if modality=='wrist_angles' else 'stored order')},electrode_configuration='16-channel wrist band for EMG',timestamps={'values':t,'units':'seconds; official training loader describes absolute Unix time','precision':'float64 storage, original clock precision unknown','packet_semantics':'unknown; repeated timestamps are not automatic rejection'},validity_masks={modality:np.isfinite(a)},target_availability={'prompts':'prompts' in f,'stages':'stages' in f,'wrist_angles':'wrist_angles' in names})
 return {'metadata':m,'signal':a}

def neuromotor_events(path,branch,table,expected_sha256,max_rows=5000,max_file_bytes=1024*1024*1024):
 """Read fixed-format source event table only after caller establishes trust.

 Pandas fixed HDF5 tables contain pickled objects; a hash is an identity check,
 not a substitute for trusting the source. The complete small table is read.
 """
 import h5py,pandas as pd
 if branch not in ('wrist','discrete_gestures','handwriting') or table not in ('stages','prompts'):raise ValueError('unsupported event table')
 if len(expected_sha256)!=64 or Path(path).stat().st_size>max_file_bytes or base.sha256(path)!=expected_sha256:raise ValueError('trusted source hash or size check failed')
 with h5py.File(path) as f:
  if f['data'].attrs.get('task')!=branch:raise ValueError('source task mismatch')
  if table not in f or len(f[table]['axis1'])>max_rows:raise ValueError('event table unavailable or too large')
 frame=pd.read_hdf(path,table)
 if len(frame)>max_rows:raise ValueError('event table too large')
 return {'events':frame,'metadata':{'dataset':'generic_neuromotor','branch':branch,'table':table,'sha256':expected_sha256,'time_units':'seconds; clock origin not independently verified','semantics':('stage intervals' if table=='stages' else 'gesture names and source event times; labeling method and independent accuracy not established' if branch=='discrete_gestures' else 'prompt appearance and participant-marked completion times'),'target_availability':{'prompt':table=='prompts'}}}

def emg1_supplement(path,expected_trial,start=0,count=256):
 import csv,itertools
 sl=_window(start,count)
 with open(path,newline='') as f:
  reader=csv.DictReader(f);rows=list(itertools.islice(reader,start,start+count));names=reader.fieldnames
 if not rows or any(r['trial_id']!=expected_trial for r in rows):raise ValueError('trial identity mismatch or empty sample')
 channels=[x for x in names if x.endswith('_deg')];values=np.array([[float(r[x]) for x in channels] for r in rows]);clock=np.array([int(r['t_ns']) for r in rows],dtype=np.int64)
 m=base.meta('emg1',expected_trial,expected_trial,None,None,path);m.update(modality_availability=['estimated pose'],raw_digital_representation='CSV decimal predictions',stored_quantization='decimal text; numerical precision source-defined',physical_conversion='angles in degrees as named in headers',units='degrees',sampling_rate_hz=None,channel_metadata={'names':channels,'order':'CSV header order'},electrode_configuration=None,timestamps={'values':clock,'units':'nanoseconds; clock domain unknown'},validity_masks={'estimated_pose':np.isfinite(values)},target_availability={'independent_target':False,'pose_predictions':True,'roles':[r['role'] for r in rows]})
 return {'metadata':m,'signal':values}

def emg1_raw_mcap_prefix(path, recording, topic, count=1, max_file_bytes=32*1024*1024):
 """Read a bounded *local prefix* of an EMG-1 MCAP; returns encoded messages, not frames.

 A prefix is not a complete MCAP. The count must be satisfied before EOF; otherwise
 the reader raises, rather than silently treating truncation as a complete stream.
 Caller must establish the release split and preserve the original byte range.
 """
 import itertools
 from mcap.reader import NonSeekingReader
 from mcap.exceptions import EndOfFile
 base.bounds(0,count)
 p=Path(path)
 if p.stat().st_size>max_file_bytes: raise ValueError('prefix exceeds byte cap')
 if not topic.startswith(('/mudra/','/ego/','/wrist_')): raise ValueError('unexpected EMG-1 topic')
 with p.open('rb') as f:
  reader=NonSeekingReader(f,record_size_limit=max_file_bytes)
  try:
   records=list(itertools.islice(reader.iter_messages(topics=[topic],log_time_order=False),count))
  except EndOfFile as exc:
   raise ValueError("prefix ended before requested messages were found") from exc
 if len(records)!=count: raise ValueError('insufficient messages in prefix')
 messages=[]
 for schema,channel,msg in records:
  messages.append({'topic':channel.topic,'schema_name':schema.name if schema else None,
    'schema_encoding':schema.encoding if schema else None,'schema':schema.data if schema else None,
    'message_encoding':channel.message_encoding,'log_time_ns':msg.log_time,
    'publish_time_ns':msg.publish_time,'sequence':msg.sequence,'data':msg.data})
 return {'metadata':{'dataset':'emg1','recording':recording,'topic':topic,
  'timestamps':'MCAP log and publish nanoseconds; clock relationships unverified',
  'validity':'message payload present; no frame or sensor validity implied',
  'units':'encoded source messages; units not inferred','scope':'local prefix only'},'messages':messages}

def putemg_video(path, recording, participant, count=1):
 """Decode at most count leading frames of a local putEMG video."""
 import cv2
 base.bounds(0,count)
 if count>16: raise ValueError('video frame limit exceeded')
 cap=cv2.VideoCapture(str(path))
 if not cap.isOpened(): raise ValueError('video cannot be opened')
 try:
  w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  if w<=0 or h<=0 or w*h>1920*1080: raise ValueError('video dimensions exceed limit')
  fps=cap.get(cv2.CAP_PROP_FPS);frames=[];times=[]
  for _ in range(count):
   ok,frame=cap.read()
   if not ok: raise ValueError('insufficient decodable frames')
   frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
 finally: cap.release()
 return {'signal':np.stack(frames),'metadata':{'dataset':'putemg','recording':recording,'participant':participant,'units':'RGB 8-bit stored values','channel_metadata':['R','G','B'],'sampling_rate_hz':fps if fps>0 else None,'timestamps':{'values':times,'units':'milliseconds relative to video; decoder reported'},'validity_masks':{'decoded':np.ones(len(frames),dtype=bool)},'target_availability':{'independent_target':False}}}

def putemg_depth(path,recording,participant,member,max_member_bytes=4*1024*1024):
 """Decode one named PNG in a putEMG depth archive without extracting paths."""
 import zipfile,cv2,struct
 with zipfile.ZipFile(path) as z:
  info=z.getinfo(member)
  if info.file_size>max_member_bytes or not member.endswith('.png'):raise ValueError('invalid depth member')
  data=z.read(info)
 if len(data)<24 or data[:8]!=b'\x89PNG\r\n\x1a\n' or data[12:16]!=b'IHDR': raise ValueError('invalid PNG header')
 width,height=struct.unpack('>II',data[16:24])
 if width==0 or height==0 or width*height>1920*1080: raise ValueError('depth dimensions exceed limit')
 image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
 if image is None or image.ndim!=2 or image.size>1920*1080:raise ValueError('invalid depth image')
 return {'signal':image,'metadata':{'dataset':'putemg','recording':recording,'participant':participant,'member':member,'member_crc32':hex(info.CRC),'units':'unknown stored image values; no depth calibration inferred','sampling_rate_hz':None,'timestamps':{'available':True,'basis':'depth_<timestamp>.png; milliseconds in corresponding record time domain per source publication','value':int(Path(member).stem.removeprefix('depth_'))},'validity_masks':{'depth':None},'target_availability':{'independent_target':False}}}

def emg1_raw_mudra_sample(message):
 """Decode one MCAP mudra.Sample JSON message; preserve all clock domains."""
 import json
 if message['schema_name']!='mudra.Sample' or message['message_encoding']!='json' or not message['topic'].startswith('/mudra/wristband_'):
  raise ValueError('not an EMG-1 Mudra sample')
 obj=json.loads(message['data']);values=np.asarray(obj['v'],dtype=float)
 kind=message['topic'].rsplit('/',1)[-1];dimensions={'emg':3,'imu_h':6,'ppg':2}
 if kind not in dimensions or values.ndim!=1 or len(values)!=dimensions[kind]:raise ValueError('invalid sample vector')
 units={'emg':'vendor amplitude units; physical scaling unavailable','imu_h':'accel xyz g; gyro xyz degrees/s','ppg':'microvolts, two optical channels'}[kind]
 return {'signal':values,'metadata':{'topic':message['topic'],'units':units,
  'sampling_rate_hz':None,'channel_metadata':'accel xyz, gyro xyz' if kind=='imu_h' else 'stored vector order',
  'timestamps':{k:obj[k] for k in ('t_host_ns','t_mono_ns','t_dev')},
  'packet':{k:obj.get(k) for k in ('i','pkg_seq','pkg_t_dev','pkg_t_host_ns')},
  'validity_masks':{'finite':np.isfinite(values)},'semantics':'sensor sample; cross-clock alignment not established'}}

def reach_modal_csv(path,channels_path,sidecar_path,recording,participant,start=0,count=256):
 """Read bounded source CSV with its recording-specific channel TSV and JSON."""
 import csv,itertools,json
 sl=_window(start,count)
 with open(channels_path,newline='') as f: channels=list(csv.DictReader(f,delimiter='\t'))
 if not channels or len(channels)>256:raise ValueError('invalid channel table')
 with open(sidecar_path) as f: sidecar=json.load(f)
 with open(path,newline='') as f: rows=list(itertools.islice(csv.reader(f),sl.start,sl.stop))
 if not rows:raise ValueError('empty sample')
 a=np.asarray(rows,dtype=float)
 if a.ndim!=2 or a.shape[1]!=len(channels)+1:raise ValueError('CSV and channel sidecar disagree')
 rates={float(c['sampling_frequency']) for c in channels}
 if len(rates)!=1 or ('SamplingFrequency' in sidecar and float(sidecar['SamplingFrequency']) not in rates):raise ValueError('sampling rate mismatch')
 return {'signal':a[:,1:],'metadata':{'dataset':'reach_grasp','recording':recording,'participant':participant,'channel_metadata':channels,'units':[c['units'] for c in channels],'sampling_rate_hz':rates.pop(),'timestamps':{'values':a[:,0],'units':'first CSV column; time origin and units not independently verified'},'validity_masks':{'finite':np.isfinite(a[:,1:])},'task_name':sidecar.get('TaskName'),'target_semantics':'source motion or tactile measurements; task name is instructed activity','synchronization_limitations':'cross-device alignment not independently verified'}}

def putemg_gesture_labels(path,recording,participant,start=0,count=256):
 """Read gesture prompts and video-derived predictions by named columns."""
 import h5py,pickletools
 sl=_window(start,count)
 with h5py.File(path) as f:
  ds=f['data/table'];raw=bytes(ds.attrs['values_block_3_kind']);names=[v for op,v,pos in pickletools.genops(raw) if op.name in ('UNICODE','BINUNICODE','SHORT_BINUNICODE')]
  required=['TRAJ_1','TRAJ_GT_NO_FILTER','TRAJ_GT','VIDEO_STAMP']
  if any(n not in names for n in required):raise ValueError('gesture label columns unavailable')
  data=np.asarray(ds.fields('values_block_3')[sl]);labels={n:data[:,names.index(n)] for n in required};ts=np.asarray(ds.fields('index')[sl])
 return {'labels':labels,'metadata':{'dataset':'putemg','recording':recording,'participant':participant,'timestamps':{'values':ts,'units':'source table index; not independently verified'},'semantics':{'TRAJ_1':'prompted gesture, -1 is rest','TRAJ_GT_NO_FILTER':'video classifier output','TRAJ_GT':'filtered video classifier output, -1 excluded','VIDEO_STAMP':'corresponding video frame timestamp; units not independently verified'},'validity_masks':{'finite':{n:np.isfinite(v) for n,v in labels.items()},'processed_label_usable':np.isfinite(labels['TRAJ_GT'])&(labels['TRAJ_GT']!=-1)},'target_availability':{'independent_ground_truth':False}}}

def putemg_force_fields(path,recording,participant,start=0,count=256):
 """Return named force and trajectory fields without assuming calibration."""
 import h5py,pickletools
 sl=_window(start,count)
 with h5py.File(path) as f:
  ds=f['data/table'];names=[v for op,v,pos in pickletools.genops(bytes(ds.attrs['values_block_3_kind'])) if op.name in ('UNICODE','BINUNICODE','SHORT_BINUNICODE')]
  chosen=[n for n in names if n.startswith('FORCE_') or n.startswith('TRAJ_')]
  if not chosen or not any(n.startswith('FORCE_') for n in chosen):raise ValueError('force fields unavailable')
  data=np.asarray(ds.fields('values_block_3')[sl]);ts=np.asarray(ds.fields('index')[sl]);values={n:data[:,names.index(n)] for n in chosen}
 return {'modalities':values,'metadata':{'dataset':'putemg','recording':recording,'participant':participant,'channel_names':chosen,'units':'unknown; source force calibration and trajectory semantics not established','timestamps':{'values':ts,'units':'source table index; units not independently established'},'validity_masks':{n:np.isfinite(v) for n,v in values.items()},'target_semantics':'force-named and trajectory-named release fields; no Newton or measurement/protocol interpretation inferred'}}

def forceband_video(path,timestamps_path,meta_path,recording,count=1):
 """Read leading frames and their capture timestamps for one ForceBand segment."""
 import json,cv2
 base.bounds(0,count)
 if count>16:raise ValueError('video frame limit exceeded')
 with open(meta_path) as f:source=json.load(f)
 if source.get('recording')!=recording:raise ValueError('recording identity mismatch')
 videos=[x for x in source.get('videos',[]) if x.get('camera')=='camera']
 if len(videos)!=1:raise ValueError('camera metadata missing or ambiguous')
 v=videos[0];ts=np.load(timestamps_path,mmap_mode='r',allow_pickle=False)
 if ts.ndim!=1 or len(ts)!=v['n_frames'] or count>len(ts):raise ValueError('timestamp count mismatch')
 cap=cv2.VideoCapture(str(path));frames=[]
 try:
  if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))!=v['width'] or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))!=v['height']:raise ValueError('video dimensions mismatch')
  if v['width']*v['height']>1920*1080:raise ValueError('video dimensions exceed limit')
  for _ in range(count):
   ok,frame=cap.read()
   if not ok:raise ValueError('insufficient decodable frames')
   frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
 finally:cap.release()
 return {'signal':np.stack(frames),'metadata':{'dataset':'forceband','recording':recording,'camera':v['camera'],'channel_order':['R','G','B'],'units':'8-bit RGB decoded values','sampling_rate_hz':v.get('fps'),'timestamps':{'values':np.asarray(ts[:count]),'units':'seconds from segment start; source capture clock'},'validity_masks':{'decoded':np.ones(count,dtype=bool),'timestamp_finite':np.isfinite(ts[:count])},'synchronization_limitations':'source asserts common clock; alignment error not independently measured'}}

def hyser_pr_label(path,task,sample_index,max_bytes=1024*1024):
 """Read PR gesture label for one one-based signal segment from source text."""
 import re
 if task not in ('dynamic','maintenance') or not isinstance(sample_index,int) or sample_index<1:raise ValueError('invalid PR task or sample')
 p=Path(path)
 if p.stat().st_size>max_bytes:raise ValueError('label file exceeds size cap')
 text=p.read_text().strip()
 if not re.fullmatch(r'\d+(?:\s*,\s*\d+)*',text):raise ValueError('unexpected label file format')
 labels=[int(x) for x in text.split(',')]
 if sample_index>len(labels):raise ValueError('sample index outside label table')
 return {'label':labels[sample_index-1],'metadata':{'task':task,'sample_index':sample_index,'label_count':len(labels),'semantics':'source gesture class for this PR segment; physical motion is not independently verified','label_provenance':str(p)}}

def grabmyo(path,recording,motion_sequence_path,start=0,count=256):
 """Read WFDB trial, separate unused channels and recover instructed gesture."""
 import re
 name=Path(recording).name
 match=re.fullmatch(r'session(\d+)_participant(\d+)_gesture(\d+)_trial(\d+)',name)
 if not match:raise ValueError('unexpected GRABMyo recording identity')
 session,participant,gesture,trial=map(int,match.groups())
 if not (1<=session<=3 and 1<=participant<=43 and 1<=gesture<=17 and 1<=trial<=7):raise ValueError('GRABMyo identifier outside source range')
 header=Path(path).with_suffix('.hea.original')
 if not header.is_file() or header.read_text().split()[0]!=name:raise ValueError('original header identity mismatch')
 seqpath=Path(motion_sequence_path)
 if seqpath.stat().st_size>65536:raise ValueError('motion sequence too large')
 names=re.findall(r"\{'([^']+)'\}",seqpath.read_text())
 if len(names)!=17:raise ValueError('unexpected motion sequence')
 r=base.read_wfdb(path,'grabmyo',recording,recording,str(participant),str(session),start,count)
 channel_names=r['metadata']['channel_metadata']['names'];expected={f'U{i}' for i in range(1,5)}
 if not expected.issubset(channel_names) or len(channel_names)!=32:raise ValueError('unexpected source channels')
 r['metadata']['channel_metadata']['structurally_used']=[n not in expected for n in channel_names]
 r['metadata']['target_availability']={'gesture_id':gesture,'gesture_name':names[gesture-1],'trial':trial,'semantics':'instructed gesture per file identity and source motion sequence'}
 return r

def hyser_record(path,source_recording,start=0,count=256):
 """Read a HySER WFDB member while validating source identity and signal role."""
 import re
 parts=Path(source_recording).parts
 if len(parts)!=3 or parts[0] not in ('pr_dataset','mvc_dataset','1dof_dataset','ndof_dataset','random_dataset'):raise ValueError('unexpected HySER path')
 match=re.fullmatch(r'subject(\d{2})_session([12])',parts[1]);name=Path(parts[2]).stem
 if not match or not 1<=int(match.group(1))<=20:raise ValueError('invalid HySER identity')
 roles=[x for x in ('raw','preprocess','force') if '_'+x+'_' in name]
 if len(roles)!=1 or (parts[0]=='pr_dataset' and roles[0]=='force'):raise ValueError('invalid HySER signal role')
 original=Path(path).with_suffix('.hea.original')
 if not original.is_file() or original.read_text().split()[0]!=name:raise ValueError('original WFDB header identity mismatch')
 r=base.read_wfdb(path,'hyser',source_recording,source_recording,match.group(1),match.group(2),start,count)
 role=roles[0];r['metadata']['signal_role']=role
 r['metadata']['target_availability']={'semantics':('five finger force sensor traces; header unit volts, no calibrated newtons inferred' if role=='force' else 'gesture labels or paired force reside in separate source files; do not pair without exact trial identity')}
 return r

def emg1_ego_pose_est(path,recording,start=0,count=256):
 """Return optical cap pose estimates and source pairing flags, not anatomical truth."""
 import h5py
 sl=_window(start,count)
 with h5py.File(path) as f:
  names=('optical_from_cap_translation_m_est','optical_from_cap_quat_xyzw_est','world_from_cap_translation_m_est','world_from_cap_quat_xyzw_est')
  out={k:np.asarray(f[k][sl]) for k in names};masks={k:np.asarray(f[k][sl],bool) for k in ('paired_emg_pose_valid','world_transform_valid')}
  times={k:np.asarray(f[k][sl]) for k in ('log_time_ns','stamp_ns')};caps=np.asarray(f['cap_ids'][:]);sides=[x.decode() if isinstance(x,bytes) else str(x) for x in f['physical_side'][:]]
  return {'modalities':out,'metadata':{'recording':recording,'cap_ids':caps,'physical_side_source_estimate':sides,'timestamps':times,'timestamp_units':'nanoseconds; source log and camera stamp clocks separate','units':'nominal metres and quaternion xyzw','validity_masks':masks,'validated':bool(f.attrs.get('validated',False)),'target_semantics':'estimated cap pose, not anatomical wrist ground truth; source pairing flag is unvalidated'}}

def emg1_ego_clock_est(path,recording,side,modality,start=0,count=256):
 """Read source-estimated device-to-host clock values, not observed clock truth."""
 import h5py
 if side not in ('left','right') or modality not in ('emg','imu_h','ppg'):raise ValueError('invalid band stream')
 sl=_window(start,count)
 with h5py.File(path) as f:
  g=f[f'bands/{side}/{modality}'];times=np.asarray(g['t_ns_est'][sl]);residual=np.asarray(g['host_residual_ns_est'][sl]);model=g['clock_model_est'][()]
  if isinstance(model,bytes):model=model.decode()
  return {'signal':times,'metadata':{'recording':recording,'side':side,'modality':modality,'units':'estimated host nanoseconds','host_residual_ns_est':residual,'clock_model_est':model,'validated':bool(f.attrs.get('validated',False)),'semantics':'derived clock fit, not independently validated synchronization'}}

def emg1_source_quality(path,branch,recording,start=0,count=256,max_file_bytes=64*1024*1024,max_json_bytes=2*1024*1024):
 """Expose release-derived QC metadata without treating flags as ground truth.

 Scalar HDF5 JSON objects are materialized before their byte limit is checked;
 the source file itself is capped, and should be hash-verified by the caller.
 """
 import h5py,json
 sl=_window(start,count);p=Path(path)
 if p.stat().st_size>max_file_bytes:raise ValueError('quality file exceeds configured size cap')
 def scalar_json(f,key):
  if key not in f or f[key].shape!=():raise ValueError('missing or non-scalar quality object')
  raw=f[key][()];raw=raw.decode('utf-8') if isinstance(raw,bytes) else str(raw)
  if len(raw.encode('utf-8'))>max_json_bytes:raise ValueError('quality object exceeds configured limit')
  obj=json.loads(raw)
  if not isinstance(obj,dict):raise ValueError('quality object must be a mapping')
  return obj
 with h5py.File(p) as f:
  if branch=='3ch-ego/extracted':
   qc=scalar_json(f,'qc');tier=scalar_json(f,'tier');segments=scalar_json(f,'segments');g=f['quality_windows'];windows={k:np.asarray(g[k][sl]) for k in g if k!='w0_ns'}
   anchor=int(g['w0_ns'][()]) if 'w0_ns' in g else None
   return {'quality_windows':windows,'metadata':{'recording':recording,'recording_identity':'caller supplied; compare source key and release manifest','quality':qc,'tier':tier,'segments':segments,'window_anchor_ns':anchor,'window_clock_semantics':'source quality clock; exact per-window interval not inferred','units':'source-specific quality measures; inspect each field','validity_masks':None,'validated':bool(f.attrs.get('validated',False)),'semantics':'release-derived quality estimates and rule labels, not independent defect or hardware-saturation ground truth'}}
  if branch=='8ch-mocap/full':
   manifest=scalar_json(f,'source/take/manifest.json');identity='/'.join(str(manifest[k]) for k in ('subject_id','session_id','trial_id'))
   if identity!=recording:raise ValueError('take identity mismatch')
   return {'metadata':{'recording':identity,'participant':str(manifest['subject_id']),'session':str(manifest['session_id']),'quality':scalar_json(f,'derived/qc_est'),'emg_timing':scalar_json(f,'derived/timing_est/emg'),'units':'native source estimates; per-field units vary','validity_masks':None,'validated':False,'semantics':'release-derived quality estimates and rule labels, not independent defect or hardware-saturation ground truth'}}
  raise ValueError('unsupported EMG-1 quality branch')

def emg1_vendor_segments(path,recording,max_bytes=65536,max_segments=1000):
 """Read weak vendor segments in their original millisecond clock."""
 import json
 p=Path(path)
 if p.stat().st_size>max_bytes:raise ValueError('vendor sidecar too large')
 obj=json.loads(p.read_text());data=obj['data'];segments=data['segments']
 if len(segments)>max_segments:raise ValueError('too many vendor segments')
 return {'segments':segments,'metadata':{'recording':recording,'clip_start_vendor_ms':data['start_ts'],'units':'vendor session milliseconds; subtract clip start for clip-relative milliseconds','semantics':'vendor-derived unverified task annotations; no validated mapping to host clock','human_ground_truth':obj.get('human_ground_truth')}}

def emg1_8ch_mcap_prefix(path,recording,topic,count=1,max_file_bytes=8*1024*1024):
 """Read bounded messages from a local 8ch-mocap MCAP prefix, preserving schemas."""
 import itertools
 from mcap.reader import NonSeekingReader
 from mcap.exceptions import EndOfFile
 base.bounds(0,count)
 if count>256 or topic not in ('/video','/video/frame_log','/emg','/imu','/ppg','/markers'):raise ValueError('unsupported topic or count')
 p=Path(path)
 if p.stat().st_size>max_file_bytes:raise ValueError('prefix exceeds byte cap')
 with p.open('rb') as f:
  reader=NonSeekingReader(f,record_size_limit=max_file_bytes)
  try:records=list(itertools.islice(reader.iter_messages(topics=[topic],log_time_order=False),count))
  except EndOfFile as exc:raise ValueError('prefix ended before requested messages') from exc
 if len(records)!=count:raise ValueError('insufficient messages')
 return {'messages':[{'topic':c.topic,'schema_name':s.name if s else None,'schema_encoding':s.encoding if s else None,'schema':s.data if s else None,'message_encoding':c.message_encoding,'log_time_ns':m.log_time,'publish_time_ns':m.publish_time,'data':m.data} for s,c,m in records], 'metadata':{'dataset':'emg1','recording':recording,'scope':'local MCAP prefix only','timestamps':'source log/publish nanoseconds; no independent synchronization claim','validity':'message presence only'}}

def emg1_stereo_est(path,expected_take,start=0,count=256):
 """Read automatically estimated stereo hand keypoints, with source masks."""
 import h5py
 sl=_window(start,count)
 with h5py.File(path) as f:
  if f.attrs.get('take_id')!=expected_take:raise ValueError('take identity mismatch')
  g=f['mediapipe_stereo_est'];keys=('keypoints_est','camera_keypoints_est','camera_keypoints_gated_est');data={k:np.asarray(g[k][sl]) for k in keys}
  masks={k:np.asarray(g[k][sl],bool) for k in ('valid_est','stereo_valid_est','digit_valid_est')}
  labels=[x.decode() if isinstance(x,bytes) else str(x) for x in g['keypoint_names_est'][:]]
  return {'modalities':data,'metadata':{'recording':expected_take,'take_id':expected_take,'keypoint_names':labels,'units':'metres per source schema','timestamps':{'values':np.asarray(g['t_ns_est'][sl]),'units':'estimated host performance epoch nanoseconds'},'validity_masks':masks,'validated':bool(f.attrs.get('validated',False)),'target_semantics':'automatic stereo keypoint estimates, not independent ground truth'}}

def emg1_ego_indexed_chunk(chunk_path,header_prefix_path,topic,max_compressed_bytes=10*1024*1024,max_uncompressed_bytes=16*1024*1024):
 """Read first message for a release topic from one bounded indexed MCAP chunk.

 Caller establishes that header and chunk came from the same source object.
 """
 from mcap.stream_reader import StreamReader,breakup_chunk
 from mcap.records import Schema,Channel,Chunk,Message
 allowed=('/mudra/wristband_left/emg','/mudra/wristband_right/emg','/mudra/wristband_left/imu_h','/mudra/wristband_right/imu_h','/mudra/wristband_left/ppg','/mudra/wristband_right/ppg','/wrist_left/image_compressed','/wrist_right/image_compressed','/ego/zed_head/right/image_compressed','/ego/zed_head/depth/image_compressed','/ego/zed_head/left/camera_info','/ego/zed_head/right/camera_info','/ego/zed_head/depth/camera_info','/tf_static','/ego/zed_head/odom','/tf','/imu/head','/wrist_right/image/camera_info','/imu/wrist_right','/wrist_left/image/camera_info','/imu/wrist_left','/mudra/wristband_right/host_clock','/mudra/wristband_left/host_clock')
 if topic not in allowed:raise ValueError('unsupported topic')
 if Path(chunk_path).stat().st_size>max_compressed_bytes:raise ValueError('chunk exceeds compressed cap')
 schemas={};channel=None
 with open(header_prefix_path,'rb') as f:
  for r in StreamReader(f,record_size_limit=max_compressed_bytes).records:
   if isinstance(r,Schema):schemas[r.id]=r
   if isinstance(r,Channel) and r.topic==topic:channel=r
   if channel and channel.schema_id in schemas:break
 if channel is None or channel.schema_id not in schemas:raise ValueError('topic schema unavailable')
 with open(chunk_path,'rb') as f:chunk=next(StreamReader(f,skip_magic=True,emit_chunks=True,record_size_limit=max_compressed_bytes).records)
 if not isinstance(chunk,Chunk) or chunk.uncompressed_size>max_uncompressed_bytes:raise ValueError('chunk uncompressed size exceeds cap or invalid')
 for msg in breakup_chunk(chunk,validate_crc=True):
  if isinstance(msg,Message) and msg.channel_id==channel.id:
   schema=schemas[channel.schema_id]
   return {'topic':topic,'schema_name':schema.name,'schema_encoding':schema.encoding,'schema':schema.data,'message_encoding':channel.message_encoding,'log_time_ns':msg.log_time,'publish_time_ns':msg.publish_time,'data':msg.data}
 raise ValueError('topic missing from indexed chunk')

def emg1_decode_depth_message(message):
 """Decode ROS compressedDepth 16UC1 PNG, without assuming physical scale."""
 import cv2,struct
 from mcap.records import Schema
 from mcap_ros2.decoder import DecoderFactory
 if message['schema_name']!='sensor_msgs/msg/CompressedImage' or message['message_encoding']!='cdr':raise ValueError('not ROS compressed image')
 schema=Schema(id=0,name=message['schema_name'],encoding=message['schema_encoding'],data=message['schema']);decode=DecoderFactory().decoder_for(message['message_encoding'],schema)
 if decode is None:raise ValueError('unsupported schema encoding')
 image=decode(message['data']);payload=bytes(image.data)
 if image.format!='16UC1; compressedDepth png' or len(payload)<36 or payload[12:20]!=b'\x89PNG\r\n\x1a\n':raise ValueError('unsupported compressed depth format')
 width,height=struct.unpack('>II',payload[28:36])
 if width==0 or height==0 or width*height>1920*1200:raise ValueError('depth dimensions exceed limit')
 data=cv2.imdecode(np.frombuffer(payload[12:],np.uint8),cv2.IMREAD_UNCHANGED)
 if data is None or data.shape!=(height,width) or data.dtype!=np.uint16:raise ValueError('unexpected depth image')
 return {'signal':data,'metadata':{'frame_id':image.header.frame_id,'timestamp_ns':image.header.stamp.sec*10**9+image.header.stamp.nanosec,'units':'unknown raw 16UC1 depth encoding; calibration not inferred','validity_masks':{'depth':None}}}

def emg1_decode_ros2_message(message):
 """Decode a supported source ROS2 payload, preserving its typed fields."""
 from mcap.records import Schema
 from mcap_ros2.decoder import DecoderFactory
 allowed=('sensor_msgs/msg/CameraInfo','sensor_msgs/msg/Imu','nav_msgs/msg/Odometry','tf2_msgs/msg/TFMessage')
 if message['schema_name'] not in allowed or message['message_encoding']!='cdr':raise ValueError('unsupported ROS2 payload')
 schema=Schema(id=0,name=message['schema_name'],encoding=message['schema_encoding'],data=message['schema']);decoder=DecoderFactory().decoder_for(message['message_encoding'],schema)
 if decoder is None:raise ValueError('unsupported ROS2 schema')
 return {'message':decoder(message['data']),'metadata':{'topic':message['topic'],'schema_name':message['schema_name'],'log_time_ns':message['log_time_ns'],'publish_time_ns':message['publish_time_ns'],'validity_masks':None,'semantics':'release ROS2 message; header and log clocks retained independently'}}

def emg1_decode_host_clock(message):
 import json
 if message['schema_name']!='mudra.HostClock' or message['message_encoding']!='json':raise ValueError('not a Mudra host clock message')
 obj=json.loads(message['data'])
 if not isinstance(obj.get('streams'),dict) or 't_host_ns' not in obj or 't_mono_ns' not in obj:raise ValueError('invalid host clock message')
 return {'message':obj,'metadata':{'topic':message['topic'],'semantics':'source-reported device clock and rate estimates; not independently validated synchronization','log_time_ns':message['log_time_ns']}}

def putemg_identity(path,expected_participant,start=0,count=256):
 """Read pandas table categories and subject values without unpickling."""
 import h5py,pickletools
 sl=_window(start,count)
 with h5py.File(path) as f:
  ds=f['data/table'];mapping={}
  for field in ds.dtype.names:
   key=field+'_kind'
   if key not in ds.attrs:continue
   try:names=[v for op,v,pos in pickletools.genops(bytes(ds.attrs[key])) if op.name in ('UNICODE','BINUNICODE','SHORT_BINUNICODE')]
   except ValueError:continue
   for i,name in enumerate(names):mapping[name]=(field,i)
  if not {'type','trajectory','subject'}.issubset(mapping):raise ValueError('required source identity fields unavailable')
  raw={name:np.asarray(ds.fields(field)[sl])[:,i] for name,(field,i) in mapping.items() if name in ('type','trajectory','subject')}
  if not len(raw['subject']) or not np.all(raw['subject']==int(expected_participant)):raise ValueError('subject identity mismatch')
  categories={}
  for name in ('type','trajectory'):
   field=mapping[name][0];table=f['data/meta/'+field+'/meta/table'][:]
   categories[name]={int(row['index']):row['values'].decode() for row in table}
   if any(int(x) not in categories[name] for x in raw[name]):raise ValueError('unknown category code')
  return {'values':raw,'metadata':{'participant':str(expected_participant),'categories':categories,'validity_masks':{name:np.isfinite(values) for name,values in raw.items()},'semantics':'source participant ID, experiment type and trajectory category; not task execution ground truth'}}

def emg2qwerty(path,recording,start=0,count=256):
 """Read bilateral EMG only; labels are separately requested."""
 import h5py
 sl=_window(start,count)
 with h5py.File(path) as f:
  g=f['emg2qwerty'];source=g.attrs.get('session_name')
  if source!=recording:raise ValueError('session identity mismatch')
  ds=g['timeseries'];rows=ds.fields(['emg_left','emg_right','time'])[sl];left=np.asarray(rows['emg_left']);right=np.asarray(rows['emg_right']);ts=np.asarray(rows['time'])
  if left.ndim!=2 or right.ndim!=2 or left.shape[1:]!=(16,) or right.shape[1:]!=(16,):raise ValueError('unexpected bilateral channel shape')
  return {'modalities':{'emg_left':left,'emg_right':right},'metadata':{'dataset':'emg2qwerty','recording':recording,'participant':str(g.attrs['user']) if 'user' in g.attrs else None,'condition':str(g.attrs['condition']) if 'condition' in g.attrs else None,'sampling_rate_hz':float(g.attrs['daq_sample_rate']) if 'daq_sample_rate' in g.attrs else None,'units':'release-native EMG; original physical scaling not independently verified','channel_metadata':{'emg_left':'16 channels in source order','emg_right':'16 channels in source order'},'timestamps':{'values':ts,'units':'absolute Unix seconds'},'validity_masks':{'emg_left':np.isfinite(left),'emg_right':np.isfinite(right)},'target_availability':{'keystrokes':'keystrokes' in g.attrs,'prompts':'prompts' in g.attrs}}}

def emg2qwerty_events(path,recording,kind,start=0,count=256,max_attribute_bytes=16*1024*1024):
 """Read a bounded event slice; source JSON attribute is materialized in full."""
 import h5py,json
 sl=_window(start,count)
 if kind not in ('keystrokes','prompts'):raise ValueError('unsupported event type')
 with h5py.File(path) as f:
  g=f['emg2qwerty']
  if g.attrs.get('session_name')!=recording:raise ValueError('session identity mismatch')
  raw=g.attrs[kind]
  if isinstance(raw,bytes):raw=raw.decode('utf-8')
  if not isinstance(raw,str) or len(raw.encode('utf-8'))>max_attribute_bytes:raise ValueError('event attribute invalid or too large')
  events=json.loads(raw)
  if not isinstance(events,list):raise ValueError('event attribute is not a list')
  return {'events':events[sl],'metadata':{'recording':recording,'participant':str(g.attrs['user']) if 'user' in g.attrs else None,'kind':kind,'total_events':len(events),'condition':str(g.attrs.get('condition','')),'timestamp_units':'absolute Unix seconds per source interface','semantics':('keylogger press and release events' if kind=='keystrokes' else 'displayed prompts; not proof of typed text'),'materialization':'entire source JSON attribute decoded before selecting event slice'}}

def ninapro_documented_mat(path,dataset,modality,role,start=0,count=256,max_file_bytes=64*1024*1024,max_elements=5000000):
 """Provisional DB6/7/8 reader based on source documentation; real data unverified.

 Only explicitly assigned train/development data are accepted. MAT v5 selected
 variables are materialized after file-size and declared-shape caps.
 """
 from scipy.io import loadmat,whosmat
 sl=_window(start,count)
 if role not in ('train','development'):raise ValueError('only training or development samples permitted')
 columns={'ninapro_db6':{'emg':16,'acc':48,'stimulus':1,'restimulus':1,'object':1,'reobject':1,'repetition':1,'rerepetition':1,'repetition_object':1},'ninapro_db7':{'emg':12,'acc':36,'gyro':36,'mag':36,'glove':18,'stimulus':1,'restimulus':1,'repetition':1,'rerepetition':1},'ninapro_db8':{'emg':16,'acc':48,'gyro':48,'mag':48,'glove':18,'stimulus':1,'restimulus':1,'repetition':1,'rerepetition':1}}
 if dataset not in columns or modality not in columns[dataset]:raise ValueError('unsupported documented modality')
 p=Path(path)
 if dataset=='ninapro_db8':
  import re
  if re.search(r'(?:^|_)a3(?:\.|_|$)',p.name,re.IGNORECASE):raise ValueError('DB8 acquisition 3 is reserved for evaluation')
 if p.stat().st_size>max_file_bytes:raise ValueError('MAT file exceeds configured size cap; bounded large-file reader required')
 variables={name:(shape,kind) for name,shape,kind in whosmat(p)}
 if modality not in variables:raise ValueError('source variable absent')
 shape,_=variables[modality]
 if len(shape)!=2 or shape[1]!=columns[dataset][modality] or int(np.prod(shape))>max_elements:raise ValueError('unexpected or oversized source variable')
 names=[modality]+([x for x in ('subj','daytesting','time') if x in variables] if dataset=='ninapro_db6' else [x for x in ('subject','exercise') if x in variables])
 data=loadmat(p,variable_names=names);values=np.asarray(data[modality][sl]);identities={k:np.asarray(data[k]).tolist() for k in names if k!=modality}
 semantics=('contralateral left-hand glove proxy; not ipsilateral force or contact' if dataset=='ninapro_db8' and modality=='glove' else 'source release field; physical units and validity unverified')
 if dataset=='ninapro_db7' and modality=='glove':semantics='source describes glove signal as uncalibrated; source also mentions quick calibration; preserve this discrepancy'
 if dataset=='ninapro_db8' and modality in ('stimulus','restimulus'):semantics='source guidance treats labels as movement timing, not classification targets'
 ident=identities.get('subj') if dataset=='ninapro_db6' else identities.get('subject')
 participant=str(np.asarray(ident).ravel()[0]) if ident is not None and np.asarray(ident).size==1 else None
 session={'day':identities.get('daytesting'),'time_of_day':identities.get('time')} if dataset=='ninapro_db6' else None
 return {'signal':values,'metadata':{'dataset':dataset,'recording':p.name,'participant':participant,'session':session,'modality':modality,'role':role,'source_identifiers':identities,'sampling_rate_hz':2000.0,'units':'unknown source-native units','channel_metadata':{'count':shape[1],'order':'source stored order; anatomical mapping unknown','orientation':'samples by channels'},'timestamps':{'available':False,'basis':'implicit row index; DB6 time variable denotes session of day'},'validity_masks':{'finite':np.isfinite(values),'source_quality_mask':'not provided'},'semantics':semantics,'verification':'source schema checked per selected file; scientific calibration and channel identities remain unverified','materialization':'entire selected MAT variable materialized before slicing; file and element limits enforced'}}

# Source-specific outputs expose the same explicit metadata fields.  Missing
# values stay None; source-specific values and masks are never overwritten.
from emgqlab.data.adapter_contract import metadata_contract as _metadata_contract
_ADAPTER_DATASETS={
 'forceband':'forceband','forceband_trials':'forceband','forceband_video':'forceband',
 'emg1':'emg1','emg1_ego_aux':'emg1','emg1_proximity':'emg1','emg1_supplement':'emg1',
 'emg1_raw_mcap_prefix':'emg1','emg1_raw_mudra_sample':'emg1','emg1_ego_pose_est':'emg1',
 'emg1_ego_clock_est':'emg1','emg1_source_quality':'emg1','emg1_vendor_segments':'emg1',
 'emg1_8ch_mcap_prefix':'emg1','emg1_stereo_est':'emg1','emg1_ego_indexed_chunk':'emg1',
 'emg1_decode_depth_message':'emg1','emg1_decode_ros2_message':'emg1','emg1_decode_host_clock':'emg1',
 'ninapro':None,'ninapro_db2_forcecal':'ninapro_db2','ninapro_documented_mat':None,
 'neuromotor':'generic_neuromotor','neuromotor_events':'generic_neuromotor',
 'putemg_video':'putemg','putemg_depth':'putemg','putemg_gesture_labels':'putemg',
 'putemg_force_fields':'putemg','putemg_identity':'putemg',
 'reach_modal_csv':'reach_grasp','hyser_pr_label':'hyser','hyser_record':'hyser','grabmyo':'grabmyo',
 'emg2qwerty':'emg2qwerty','emg2qwerty_events':'emg2qwerty'}
for _adapter_name,_dataset_hint in _ADAPTER_DATASETS.items():
 globals()[_adapter_name]=_metadata_contract(globals()[_adapter_name],_dataset_hint)
del _adapter_name,_dataset_hint
