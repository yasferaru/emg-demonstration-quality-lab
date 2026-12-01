"""Bounded, metadata-explicit readers. Unknown fields remain None; caller supplies identities."""
from pathlib import Path
import csv,hashlib,sys
import numpy as np

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def meta(dataset,recording,parent,participant,session,source,**kw):
 return dict(dataset=dataset,recording=recording,parent_recording=parent,participant=participant,session=session,task_id=None,trial_id=None,duration_seconds=None,provenance={'path':str(source),'sha256':sha256(source)},modality_availability=[],raw_digital_representation=None,stored_quantization=None,gains=None,baselines=None,physical_conversion=None,units=None,sampling_rate_hz=None,channel_metadata=None,electrode_configuration=None,timestamps=None,target_availability=None,validity_masks=None,calibration_limitations='Unknown unless separately established',synchronization_limitations='Clock alignment and source filter phase not independently established',**kw)

def bounds(start,count):
 if not isinstance(start,int) or not isinstance(count,int) or start<0 or count<1 or count>100000:raise ValueError('start >=0 and 1 <= count <=100000 required')

def read_forceband(path,recording,parent,participant=None,session=None,start=0,count=1024,include_target=False):
 import h5py
 bounds(start,count); path=Path(path);m=meta('forceband',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  g=f['forceband/timeseries']; n=len(g['emg']); sl=slice(start,min(start+count,n));emg=np.asarray(g['emg'][sl]); t=np.asarray(g['timestamps'][sl]);valid=np.asarray(g['valid'][sl],dtype=bool); target=np.asarray(g['force'][sl]) if include_target and 'force' in g else None
  m.update(modality_availability=[k for k in ('emg','imu','force') if k in g],raw_digital_representation=str(g['emg'].dtype),sampling_rate_hz=None,units='release-native EMG and force units; verify physical calibration',channel_metadata={'emg_count':emg.shape[1],'channel_names':'not supplied in timeseries'},timestamps={'available':True,'values':t},validity_masks={'emg':valid},validity_semantics='source valid is a joint EMG/force availability annotation, not an independently verified clean-EMG mask',target_availability={'force': 'force' in g},stored_quantization='float32 stored EMG; original ADC/quantization unknown',physical_conversion='release values; upstream scaling not established',electrode_configuration='8-channel wearable; exact placement per subject not established')
  m['sampling_rate_hz']=float(f.attrs['sample_rate_hz']) if 'sample_rate_hz' in f.attrs else None
  m['duration_seconds']=float(n/m['sampling_rate_hz']) if m['sampling_rate_hz'] else None
  m['timestamps'].update(units='seconds from segment start',clock_semantics='processed/evened source timestamps; original device synchronization unknown')
 return {'metadata':m,'signal':emg,'target':target}

def read_wfdb(path,dataset,recording,parent,participant=None,session=None,start=0,count=1024):
 bounds(start,count); path=Path(path);sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmark/hyser_confirmation/env'));import pandas as pd;pd.options.future.infer_string=False;import wfdb
 h=wfdb.rdheader(str(path));end=min(start+count,h.sig_len);r=wfdb.rdrecord(str(path),sampfrom=start,sampto=end,physical=False); digital=np.asarray(r.d_signal); gain=np.asarray(h.adc_gain);baseline=np.asarray(h.baseline);valid=digital!=-32768; physical=(digital-baseline)/gain;physical=np.where(valid,physical,np.nan)
 m=meta(dataset,recording,parent,participant,session,path.with_suffix('.hea'));m.update(provenance={'header_sha256':sha256(path.with_suffix('.hea')),'data_sha256':sha256(path.with_suffix('.dat')),'record_path':str(path)},modality_availability=['signal'],raw_digital_representation={'dtype':str(digital.dtype),'format':list(h.fmt)},stored_quantization='WFDB format and per-channel gain; original hardware ADC unknown',gains=gain,baselines=baseline,physical_conversion='(digital - baseline) / gain; -32768 missing for checked format 16',units=h.units,sampling_rate_hz=h.fs,duration_seconds=float(h.sig_len/h.fs) if h.fs else None,channel_metadata={'names':h.sig_name,'count':h.n_sig},electrode_configuration='header channel names; placement must be independently verified',timestamps={'available':False,'relative_sample_index':True},validity_masks={'signal':valid},target_availability={'not_in_this_record':True})
 return {'metadata':m,'signal':physical,'digital':digital,'target':None}

def read_emg2pose(path,recording,parent,participant=None,session=None,start=0,count=1024,include_target=False):
 import h5py
 bounds(start,count);m=meta('emg2pose',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  group=f['emg2pose'];ds=group['timeseries'];fields=['emg','time']+(['joint_angles'] if include_target else []);a=ds.fields(fields)[start:start+count]
  attrs={k:(v.item() if isinstance(v,np.generic) else v) for k,v in group.attrs.items()}
  for supplied,key in ((participant,'user'),(session,'session')):
   if supplied is not None and key in attrs and str(supplied)!=str(attrs[key]):raise ValueError('source '+key+' mismatch')
  mask={'emg':np.isfinite(a['emg'])}
  if include_target:
   angles=a['joint_angles'];mask['joint_angles_finite']=np.isfinite(angles);mask['no_ik_failure_source']=~np.all(np.isclose(angles,0),axis=-1)
  joints=['THUMB_CMC_FE','THUMB_CMC_AA','THUMB_MCP_FE','THUMB_IP_FE']+[f'{finger}_{joint}_{axis}' for finger in ('INDEX','MIDDLE','RING','PINKY') for joint,axis in (('MCP','AA'),('MCP','FE'),('PIP','FE'),('DIP','FE'))]
  m.update(modality_availability=['emg','joint_angles'],raw_digital_representation=str(ds.dtype['emg']),stored_quantization='float32 storage; original quantization unknown',physical_conversion='release-native values; source scaling not independently established',units={'emg':'unknown','joint_angles':'radians'},sampling_rate_hz=float(attrs['sample_rate']) if 'sample_rate' in attrs else None,channel_metadata={'emg_count':16,'joint_names':joints},electrode_configuration='16-channel wrist array; exact fit/placement unknown',timestamps={'available':True,'values':a['time'],'units':'absolute Unix seconds'},validity_masks=mask,target_availability={'joint_angles':True},source_attributes=attrs)
 return {'metadata':m,'signal':a['emg'],'target':a['joint_angles'] if include_target else None}

def read_reach_csv(path,recording,parent,participant=None,session=None,start=0,count=1024):
 bounds(start,count);m=meta('reach_grasp',recording,parent,participant,session,path)
 with open(path,newline='') as f:
  import itertools
  rows=list(itertools.islice(csv.reader(f),start,start+count))
 a=np.asarray(rows,dtype=float);m.update(modality_availability=['signal'],raw_digital_representation='CSV decimal values; original digital encoding unknown',stored_quantization=None,physical_conversion='CSV native values; verify source sidecar',units='unknown without sidecar',sampling_rate_hz=None,channel_metadata={'count':a.shape[1]-1,'names':None},timestamps={'available':True,'values':a[:,0]},validity_masks={'signal':np.isfinite(a[:,1:])},target_availability={'not_in_this_file':True},electrode_configuration='unknown without recording-specific metadata')
 return {'metadata':m,'signal':a[:,1:],'target':None}

def read_putemg(path,recording,parent,participant=None,session=None,start=0,count=1024,include_target=False):
 import h5py,pickletools
 bounds(start,count);m=meta('putemg',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  ds=f['data/table']; raw=bytes(ds.attrs['values_block_3_kind']);names=[v for op,v,pos in pickletools.genops(raw) if op.name in ('UNICODE','BINUNICODE','SHORT_BINUNICODE')]; ix=[i for i,n in enumerate(names) if n.startswith('EMG_') and n[4:].isdigit()]; fi=[i for i,n in enumerate(names) if n.startswith('FORCE_')];assert len(ix)==24
  chunk=ds[start:start+count];a=np.asarray(chunk['values_block_3'][:,ix]); force=np.asarray(chunk['values_block_3'][:,fi]) if include_target and fi else None;m.update(modality_availability=['emg']+(['force'] if fi else []),raw_digital_representation=str(a.dtype),stored_quantization='float storage; native ADC unknown',physical_conversion='unknown source scaling; treat as native values',units='unknown',sampling_rate_hz=None,channel_metadata={'names':[names[i] for i in ix],'count':len(ix)},electrode_configuration='24-channel configuration; verify placement',timestamps={'index':chunk['index'],'units':'unknown'},validity_masks={'emg':np.isfinite(a)},target_availability={'force_columns':[names[i] for i in fi]});return {'metadata':m,'signal':a,'target':force}

def read_numpy(path,key,start=0,count=1024):
 bounds(start,count);p=Path(path)
 if p.suffix=='.npy': a=np.load(p,mmap_mode='r',allow_pickle=False);return np.asarray(a[start:start+count])
 raise ValueError('NPZ compression cannot guarantee bounded expansion; convert verified data to NPY first')

def read_mat(path,key,start=0,count=1024,max_bytes=64*1024*1024):
 from scipy.io import loadmat
 bounds(start,count);p=Path(path)
 if p.stat().st_size>max_bytes:raise ValueError('MAT v5 cannot be streamed; bounded file-size policy exceeded')
 a=loadmat(p,variable_names=[key])[key];return np.asarray(a[start:start+count])

def read_hdf5(path,key,start=0,count=1024):
 import h5py
 bounds(start,count)
 with h5py.File(path) as f:return np.asarray(f[key][start:start+count])

def read_emg1(path,branch,recording,parent,participant=None,session=None,start=0,count=1024,side='left'):
 import h5py
 bounds(start,count);m=meta('emg1',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  if branch=='3ch-ego/extracted':
   if side not in ('left','right'):raise ValueError('invalid side')
   prefix='bands/'+side+'/emg/'; ds=f[prefix+'v'];clock=np.asarray(f[prefix+'t_host_ns'][start:start+count]);a=np.asarray(ds[start:start+count]);mask=np.isfinite(a);mods=['bilateral EMG','IMU','PPG'];clock_unit='host nanoseconds'; geometry='3 channels on each wrist; anatomical channel geometry unknown'
   group=f[prefix];sl=slice(start,start+count);m['clock_context']={'device_ticks':np.asarray(group['t_dev'][sl]) if 't_dev' in group else None,'device_tick_units':'nominal microseconds, not independently calibrated','packet_sequence':np.asarray(group['pkg_seq'][sl]) if 'pkg_seq' in group else None,'sample_index_in_packet':np.asarray(group['i'][sl]) if 'i' in group else None,'timestamp_kind_attribute':str(group.attrs.get('timestamp_kind','unknown')),'host_clock_note':'source documentation calls host timestamps observations; file attributes may describe them as estimated; preserve both descriptions and see timestamp registry'}
  elif branch=='8ch-mocap/full':
   ds=f['emg/data'];a=np.asarray(ds[start:start+count]);clock=np.asarray(f['emg/t_ns'][start:start+count]);mask=np.asarray(f['emg/finite'][start:start+count],dtype=bool)&np.isfinite(a);mods=['EMG','IMU','PPG','mocap','camera'];clock_unit='nanoseconds; clock origin and synchronization not verified';geometry='8-channel wrist band; per-channel placement unknown'
  else:raise ValueError('unsupported source-specific branch')
  m.update(modality_availability=mods,raw_digital_representation=str(ds.dtype),stored_quantization='float samples; source ADC unknown',physical_conversion='release native; original scaling unknown',units='unknown',sampling_rate_hz=None,channel_metadata={'count':a.shape[1],'order':'stored order; anatomy unknown'},electrode_configuration=geometry,timestamps={'values':clock,'units':clock_unit},validity_masks={'emg':mask},target_availability={'weak_or_derived_labels':'present in source release; semantics require branch-specific review'})
 return {'metadata':m,'signal':a,'target':None}

def read_neuromotor(path,branch,recording,parent,participant=None,session=None,start=0,count=1024,include_target=False):
 import h5py
 if branch not in ('wrist','discrete_gestures','handwriting'):raise ValueError('unknown branch')
 bounds(start,count);m=meta('generic_neuromotor',recording,parent,participant,session,path)
 with h5py.File(path) as f:
  ds=f['data']; rows=ds[start:start+count]; a=rows['emg'];names=ds.dtype.names;target=rows['wrist_angles'] if include_target and 'wrist_angles' in names else None
  m.update(modality_availability=['emg']+(['wrist_angles'] if 'wrist_angles' in names else []),raw_digital_representation=str(ds.dtype['emg']),stored_quantization='float samples; original ADC unknown',physical_conversion='release native; source scaling not independently verified',units='unknown pending release-unit audit',sampling_rate_hz=2000.0,channel_metadata={'count':a.shape[1],'order':'stored order; anatomy unknown'},electrode_configuration='16-channel wrist band',timestamps={'values':rows['time'],'units':'seconds; official training loader describes absolute Unix time','precision':'float64 storage; original clock precision unknown','packet_semantics':'unknown; repeats do not by themselves establish packet batching'},validity_masks={'emg':np.isfinite(a)},target_availability={'wrist_angles':'wrist_angles' in names,'prompts':'prompts' in f,'stages':'stages' in f})
 return {'metadata':m,'signal':a,'target':target}

def read_ninapro_archive(path,dataset,member,recording,parent,participant,session=None,start=0,count=1024,include_target=False,max_member_bytes=256*1024*1024):
 import zipfile,re
 from scipy.io import loadmat
 if dataset not in ('ninapro_db2','ninapro_db5'):raise ValueError('dataset not verified')
 bounds(start,count);m=meta(dataset,recording,parent,participant,session,path)
 with zipfile.ZipFile(path) as z:
  info=z.getinfo(member)
  if info.file_size>max_member_bytes:raise ValueError('MAT member exceeds configured decompression limit')
  with z.open(info) as f:d=loadmat(f,variable_names=['emg','frequency','subject','exercise']+(['stimulus','restimulus','glove','force'] if include_target else []))
  subject=int(np.asarray(d['subject']).ravel()[0]);exercise=int(np.asarray(d['exercise']).ravel()[0])
  if participant is not None and int(participant)!=subject:raise ValueError('subject identity mismatch')
  match=re.search(r'(?:^|_)E(\d+)(?:_|\.)',Path(member).name,re.IGNORECASE);file_exercise=int(match.group(1)) if match else None
  data=d['emg'];assert data.ndim==2;signal=np.asarray(data[start:start+count]); target={k:v[start:start+count] for k,v in d.items() if k in ('stimulus','restimulus','glove','force')};fr=np.asarray(d.get('frequency',[])).ravel();m.update(modality_availability=['emg'],raw_digital_representation=str(data.dtype),stored_quantization='MAT stored signal; ADC unknown',physical_conversion='release native scaling; physical units require source verification',units='unknown',sampling_rate_hz=float(fr[0]) if fr.size==1 else (2000.0 if dataset=='ninapro_db2' else 200.0),channel_metadata={'count':signal.shape[1],'order':'stored order'},electrode_configuration='source-specific; verify placement',timestamps={'available':False,'relative_sample_index':True},validity_masks={'emg':np.isfinite(signal)},target_availability={'labels':'separate MAT variables; verify exercise semantics'},exercise_identity={'member_name_exercise':file_exercise,'internal_exercise':exercise,'mismatch':file_exercise is not None and file_exercise!=exercise},provenance={'path':str(path),'sha256':sha256(path),'member':member,'member_crc32':hex(info.CRC),'member_uncompressed_bytes':info.file_size})
 return {'metadata':m,'signal':signal,'target':target if include_target else None}
