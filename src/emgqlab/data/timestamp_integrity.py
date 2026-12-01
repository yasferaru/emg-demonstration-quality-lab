"""Non-mutating timestamp diagnostics; observed patterns are not diagnoses.

Clock units and domain must be explicit for physical-rate/alignment claims. Steps
are calculated before scaling, preserving integer nanosecond epoch precision.
"""
from __future__ import annotations
import math
import numpy as np

SCALE={'s':1.0,'ms':1e-3,'us':1e-6,'ns':1e-9}

def _numeric(values):
 a=np.asarray(values)
 if a.ndim!=1 or a.dtype.kind not in 'iuf':raise ValueError('timestamps must be a one-dimensional numeric array')
 if a.dtype.kind=='u' and a.size and int(a.max())>np.iinfo(np.int64).max:raise ValueError('unsigned timestamp exceeds int64')
 if not np.all(np.isfinite(a)):raise ValueError('nonfinite timestamps must be handled explicitly')
 return a.astype(np.int64,copy=False) if a.dtype.kind in 'iu' else a.astype(np.float64,copy=False)

def _diff(a):
 if len(a)<2:return np.array([],dtype=a.dtype)
 if a.dtype.kind=='i' and int(a.max())-int(a.min())>np.iinfo(np.int64).max:raise ValueError('timestamp span exceeds safe integer arithmetic')
 return np.diff(a)

def _runs(mask):
 if not len(mask):return []
 edge=np.diff(np.r_[False,mask,False].astype(np.int8));return (np.flatnonzero(edge==-1)-np.flatnonzero(edge==1)).tolist()

def analyze_timestamps(values, *, unit=None, clock_domain=None, nominal_rate_hz=None, packet_ids=None, gap_factor=3.0, reset_seconds=1.0, max_examples=20):
 """Return descriptive metrics; no rejection or data changes are performed.

 `unit=None` indicates unknown scale. Positive-step quantiles, gaps and reset
 magnitudes are native units; `positive_seconds` only exists with known unit.
 Large backwards steps are reset *suspicions*, not reset confirmations.
 """
 if unit is not None and unit not in SCALE:raise ValueError('unsupported unit')
 if nominal_rate_hz is not None and (not np.isfinite(nominal_rate_hz) or nominal_rate_hz<=0):raise ValueError('invalid nominal rate')
 if gap_factor<=1 or reset_seconds<=0:raise ValueError('invalid detection threshold')
 a=_numeric(values);d=_diff(a);pos=d[d>0];neg=np.flatnonzero(d<0);zero=np.flatnonzero(d==0)
 positive_quantiles={str(q):float(np.quantile(pos,q)) for q in (0,0.5,0.9,0.99,1)} if len(pos) else None
 baseline=(1.0/(nominal_rate_hz*SCALE[unit]) if nominal_rate_hz is not None and unit in SCALE else float(np.median(pos)) if len(pos) else None)
 threshold=gap_factor*baseline if baseline is not None else None
 gaps=np.flatnonzero(d>threshold) if threshold is not None else np.array([],dtype=int)
 reset_threshold=max(10*baseline if baseline is not None else 0, reset_seconds/SCALE[unit] if unit in SCALE else 0) or None
 resets=np.flatnonzero(d < -reset_threshold) if reset_threshold is not None else np.array([],dtype=int)
 resolution=float(np.min(pos)) if len(pos) else None
 quantum=None
 if len(pos) and a.dtype.kind=='i':quantum=int(np.gcd.reduce(pos.astype(np.int64)))
 duplicates=int(len(a)-len(np.unique(a)))
 equal_runs=np.asarray(_runs(d==0),dtype=np.int64)+1
 elapsed=float(a[-1]-a[0])*SCALE[unit] if len(a)>1 and unit in SCALE else None
 effective=float((len(a)-1)/elapsed) if elapsed is not None and elapsed>0 and len(neg)==0 else None
 packet=None
 if packet_ids is not None:
  packet_ids=np.asarray(packet_ids)
  if packet_ids.ndim!=1 or len(packet_ids)!=len(a):raise ValueError('packet IDs must match timestamp length')
  same=packet_ids[1:]==packet_ids[:-1]
  packet_lengths=np.diff(np.r_[0,np.flatnonzero(~same)+1,len(packet_ids)])
  packet={'adjacent_same_packet':int(same.sum()),'zero_steps_within_packet':int(np.count_nonzero((d==0)&same)),'negative_steps_within_packet':int(np.count_nonzero((d<0)&same)),'negative_steps_at_packet_boundary':int(np.count_nonzero((d<0)&~same)),'packet_run_length_quantiles':{str(q):float(np.quantile(packet_lengths,q)) for q in (0,0.5,0.9,1)} if len(packet_lengths) else None}
 result={'count':len(a),'unit':unit,'clock_domain':clock_domain or 'unknown','strictly_increasing':bool(np.all(d>0)) if len(d) else None,'non_decreasing':bool(np.all(d>=0)) if len(d) else None,'zero_steps':len(zero),'negative_steps':len(neg),'duplicate_values_beyond_first':duplicates,'equal_timestamp_run_length_quantiles':{str(q):float(np.quantile(equal_runs,q)) for q in (0,0.5,0.9,1)} if len(equal_runs) else None,'positive_step_quantiles_native':positive_quantiles,'min_positive_step_native':resolution,'integer_step_gcd_native':quantum,'float_ulp_at_start_native':float(np.spacing(a[0])) if len(a) and a.dtype.kind=='f' else None,'nominal_rate_hz':nominal_rate_hz,'gap_threshold_native':threshold,'gap_count':len(gaps),'reset_suspicion_threshold_native':reset_threshold,'reset_suspicion_count':len(resets),'effective_rate_hz_endpoint':effective,'elapsed_seconds':elapsed,'zero_step_indices':zero[:max_examples].tolist(),'negative_step_indices':neg[:max_examples].tolist(),'gap_step_indices':gaps[:max_examples].tolist(),'reset_step_indices':resets[:max_examples].tolist(),'packet':packet,'interpretation':'descriptive; repeated values are not automatic rejection; gaps and reset suspicion are heuristic; no correction performed'}
 if positive_quantiles is not None and unit in SCALE:result['positive_step_quantiles_seconds']={k:v*SCALE[unit] for k,v in positive_quantiles.items()}
 return result

def compare_clocks(a,b, *, unit=None, shared_clock=False, mode='paired'):
 """Compare paired samples or nearest coverage, only for a declared shared domain.

 Nearest deltas describe timestamp coverage, not independent sync accuracy. No
 sorting, interpolation or resampling is performed; nearest requires ordered input.
 """
 x,y=_numeric(a),_numeric(b)
 if not shared_clock:return {'available':False,'reason':'clock domain relationship unknown; not comparable'}
 if unit not in SCALE:return {'available':False,'reason':'common timestamp unit unknown'}
 if not len(x) or not len(y):return {'available':False,'reason':'empty input'}
 if x.dtype.kind!=y.dtype.kind:return {'available':False,'reason':'mixed integer and float clocks can lose precision; explicit conversion required'}
 if x.dtype.kind=='i' and max(int(x.max()),int(y.max()))-min(int(x.min()),int(y.min()))>np.iinfo(np.int64).max:raise ValueError('clock span exceeds safe arithmetic')
 if mode=='paired':
  if len(x)!=len(y):raise ValueError('paired comparison requires equal lengths')
  delta=y-x
 elif mode=='nearest':
  if np.any(_diff(x)<0) or np.any(_diff(y)<0):return {'available':False,'reason':'nearest comparison requires non-decreasing source order; no sorting performed'}
  j=np.searchsorted(y,x,side='left');lo=np.maximum(j-1,0);hi=np.minimum(j,len(y)-1)
  dl=y[lo]-x;dh=y[hi]-x;delta=np.where(np.abs(dl)<=np.abs(dh),dl,dh)
 else:raise ValueError('mode must be paired or nearest')
 d=np.asarray(delta,dtype=np.float64)*SCALE[unit]
 return {'available':True,'mode':mode,'count':len(d),'median_offset_seconds':float(np.median(d)),'p95_absolute_offset_seconds':float(np.quantile(np.abs(d),0.95)),'max_absolute_offset_seconds':float(np.max(np.abs(d))),'interpretation':'descriptive timestamp difference, not independent synchronization accuracy'}
