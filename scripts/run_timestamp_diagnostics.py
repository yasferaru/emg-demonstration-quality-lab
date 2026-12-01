"""Bounded, timestamp-only checks; source observations are never changed."""
from pathlib import Path
import csv,hashlib,json
import h5py,numpy as np
from emgqlab.data.timestamp_integrity import analyze_timestamps,compare_clocks
from emgqlab.paths import READER_SAMPLES_DIR, RESULTS_DATA_AUDIT, TIMESTAMP_SAMPLES_DIR
P=TIMESTAMP_SAMPLES_DIR;O=RESULTS_DATA_AUDIT;M=READER_SAMPLES_DIR;rows=[];details=[];align=[];plateaus=[];sources={}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def windows(n):
 size=min(100000,n);starts=sorted(set((0,max(0,n//2-size//2),max(0,n-size))))
 return [(s,s+size) for s in starts]
def source(p):
 if str(p) not in sources:sources[str(p)]={'sha256_local':digest(p),'bytes':p.stat().st_size}
 return sources[str(p)]['sha256_local']
def add(dataset,branch,recording,p,field,start,t,unit,clock,rate=None,packet=None):
 res=analyze_timestamps(t,unit=unit,clock_domain=clock,nominal_rate_hz=rate,packet_ids=packet);res.update(dataset=dataset,branch=branch,recording=recording,split='train',path=str(p.relative_to(R)),source_sha256=source(p),field=field,start_index=start,end_index_exclusive=start+len(t));details.append(res)
 def js(v):return json.dumps(v,separators=(',',':')) if isinstance(v,(list,dict)) else v
 names=['dataset','branch','recording','split','path','source_sha256','field','start_index','end_index_exclusive','count','unit','clock_domain','nominal_rate_hz','strictly_increasing','non_decreasing','duplicate_values_beyond_first','zero_steps','negative_steps','positive_step_quantiles_native','positive_step_quantiles_seconds','min_positive_step_native','integer_step_gcd_native','float_ulp_at_start_native','elapsed_seconds','effective_rate_hz_endpoint','gap_threshold_native','gap_count','reset_suspicion_threshold_native','reset_suspicion_count','zero_step_indices','negative_step_indices','gap_step_indices','reset_step_indices','packet']
 row={k:js(res.get(k)) for k in names}
 for k in ('zero_step_indices','negative_step_indices','gap_step_indices','reset_step_indices'):row[k+'_absolute']=json.dumps([start+i for i in res[k]])
 rows.append(row);return res
def paired_align(recording,kind,x,y,mode='paired'):
 d=compare_clocks(x,y,unit='ns',shared_clock=True,mode=mode);align.append(dict(dataset='emg1',recording=recording,comparison=kind,details=d))
clips=[('20260929_egox-005_060356_c7c94f56',M/'more/emg1_3ch-ego_extracted.hdf5'),('20260929_egox-005_060856_3c56e012',P/'20260929_egox-005_060856_3c56e012.h5'),('20260929_egox-009_051837_a29d121f',P/'20260929_egox-009_051837_a29d121f.h5')]
for rec,path in clips:
 with h5py.File(path) as f:
  assert f.attrs['clip_id']==rec
  estpath=M/'more/emg1_ego_train_sensor_est.h5' if rec==clips[0][0] else None
  with h5py.File(estpath) if estpath else __import__('contextlib').nullcontext() as est:
   for side in ('left','right'):
    g=f[f'bands/{side}/emg'];n=len(g['t_dev'])
    for start,stop in windows(n):
     sl=slice(start,stop);packet=np.asarray(g['pkg_seq'][sl]);host=np.asarray(g['t_host_ns'][sl]);dev=np.asarray(g['t_dev'][sl]);pkg=np.asarray(g['pkg_t_host_ns'][sl])
     add('emg1','3ch-ego/extracted',rec,path,side+'/emg/t_host_ns',start,host,'ns','recorder host; L1 attribute says estimated',2133.333333,packet)
     add('emg1','3ch-ego/extracted',rec,path,side+'/emg/t_dev',start,dev,'us','device ticks nominal microseconds',2133.333333,packet)
     add('emg1','3ch-ego/extracted',rec,path,side+'/emg/pkg_t_host_ns',start,pkg,'ns','host packet timestamp',None,packet)
     if est is not None:
      te=np.asarray(est[f'bands/{side}/emg/t_ns_est'][sl]);add('emg1','3ch-ego/estimated',rec,estpath,side+'/emg/t_ns_est',start,te,'ns','estimated host-aligned derived clock',2133.333333,packet);paired_align(rec,side+f' original host vs derived fit, indices {start}:{stop}',host,te)
   if est is not None:
    e=np.asarray(est['bands/left/emg/t_ns_est'][:100000]);i=np.asarray(est['bands/left/imu_h/t_ns_est'][:100000]);lo=max(e[0],i[0]);hi=min(e[-1],i[-1]);e=e[(e>=lo)&(e<=hi)];i=i[(i>=lo)&(i<=hi)];paired_align(rec,'left EMG vs left IMU nearest in overlapping first 100000 derived timestamps',e,i,'nearest')
    camera=np.asarray(f['head_left_frames/log_time'][:]);lo=max(e[0],camera[0]);hi=min(e[-1],camera[-1]);ee=e[(e>=lo)&(e<=hi)];cc=camera[(camera>=lo)&(camera<=hi)];paired_align(rec,'head-frame recorder log time vs derived EMG nearest in overlap',cc,ee,'nearest')
neu=[('wrist','wrist_user_022_dataset_000.hdf5',M/'more/generic_neuromotor_wrist.hdf5'),('wrist','wrist_user_000_dataset_000.hdf5',P/'wrist_user_000_dataset_000.hdf5.h5'),('handwriting','handwriting_user_007_dataset_002.hdf5',M/'more/generic_neuromotor_handwriting.hdf5'),('discrete_gestures','discrete_gestures_user_033_dataset_000.hdf5',M/'more/generic_neuromotor_discrete_gestures.hdf5')]
for branch,rec,path in neu:
 with h5py.File(path) as f:
  ds=f['data'];assert ds.attrs['task']==branch
  for start,stop in windows(len(ds)):
   t=np.asarray(ds.fields('time')[start:stop]);r=add('generic_neuromotor',branch,rec,path,'data/time',start,t,'s','absolute Unix seconds per official loader; acquisition clock unknown',2000)
   edge=np.r_[0,np.flatnonzero(np.diff(t)!=0)+1,len(t)];lengths=np.diff(edge);jumps=np.diff(t[edge[:-1]])
   if len(jumps)>1:
    n=min(len(lengths)-1,len(jumps));ll=lengths[:n];jj=jumps[:n];corr=float(np.corrcoef(ll,jj)[0,1]) if np.std(ll)>0 and np.std(jj)>0 else None
    plateaus.append({'recording':rec,'branch':branch,'start_index':start,'plateau_count':len(lengths),'median_plateau_rows':float(np.median(lengths)),'max_plateau_rows':int(np.max(lengths)),'median_positive_time_jump_s':float(np.median(jj[jj>0])) if np.any(jj>0) else None,'prior_run_length_vs_next_jump_correlation':corr,'interpretation':'consistent with possible batching or coarse timestamps; no packet IDs, correlation not proof of mechanism'})
# Additional accessible training streams; explicit row clocks only.
extra=[('forceband','dataset','2025-10-12-17-53-25',M/'forceband_train.hdf5','forceband/timeseries/timestamps',None,'s','processed segment-relative clock',1000),('emg2pose','dataset','recording-14_right',M/'emg2pose.hdf5','emg2pose/timeseries','time','s','Unix seconds per source reader',2000),('emg2qwerty','dataset','2020-08-13-1597355141-keystrokes',M/'more/emg2qwerty_train.hdf5','emg2qwerty/timeseries','time','s','Unix seconds per source reader',2000),('putemg','emg_force/data-hdf5','training sample',M/'putemg.hdf5','data/table','index',None,'index semantics unknown',None),('emg1','8ch-mocap/full','training take',M/'more/emg1_8ch-mocap_full.hdf5','emg/t_ns',None,'ns','host performance clock; sync unknown',2000)]
for dataset,branch,rec,path,field,member,unit,clock,rate in extra:
 with h5py.File(path) as f:
  ds=f[field]
  for start,stop in windows(len(ds)):
   a=np.asarray(ds.fields(member)[start:stop] if member else ds[start:stop]);add(dataset,branch,rec,path,field+('/'+member if member else ''),start,a,unit,clock,rate)
with (O/'Timestamp_Integrity_Results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(P/'Timestamp_Integrity_Details.json').write_text(json.dumps(details,indent=2)+'\n');(O/'Cross_Modality_Comparisons.json').write_text(json.dumps(align,indent=2)+'\n');(O/'Neuromotor_Plateau_Analysis.json').write_text(json.dumps(plateaus,indent=2)+'\n');(P/'Timestamp_Input_Hashes.json').write_text(json.dumps(sources,indent=2)+'\n')
print('timestamp windows',len(rows),'comparisons',len(align),'inputs',len(sources))
