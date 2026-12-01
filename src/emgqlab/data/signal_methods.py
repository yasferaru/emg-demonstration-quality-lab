"""Dataset-aware signal utilities. Unknown acquisition evidence stays unknown."""
import numpy as np
from scipy import signal

def physical(digital, gain, baseline):
    if gain == 0: raise ValueError('gain must be nonzero')
    return (np.asarray(digital, dtype=float) - baseline) / gain

def interpret(digital, lo, hi, saturation_evidence=None, verified_saturation=None, amplitude_anomaly=None, distribution_shift=None):
    x=np.asarray(digital); finite=x[np.isfinite(x)]
    if finite.size==0: raise ValueError('no finite samples')
    endpoint=float(np.mean((finite==lo)|(finite==hi)))
    unique=np.unique(finite)
    return {'digital_endpoint_occupancy':endpoint,'verified_acquisition_saturation':verified_saturation,'suspected_acquisition_saturation':saturation_evidence if saturation_evidence is not None else None,'quantization':{'distinct_values':int(len(unique)),'integer_values':bool(np.all(unique==np.round(unique)))},'statistical_amplitude_anomaly':amplitude_anomaly,'distribution_shift':distribution_shift,'unknown_acquisition_mechanism':saturation_evidence is None and verified_saturation is None}

def integrity(x, fs, times=None):
    x=np.asarray(x,dtype=float); x=x[:,None] if x.ndim==1 else x
    if fs<=0: raise ValueError('sampling rate must be positive')
    return {'missing':int(np.sum(~np.isfinite(x))),'channel_variance':np.nanvar(x,axis=0).tolist(),'flatline':(np.nanstd(x,axis=0)==0).tolist(),'duplicate_pairs':[(i,j) for i in range(x.shape[1]) for j in range(i) if np.array_equal(x[:,i],x[:,j],equal_nan=True)],'timestamp_irregularity':None if times is None else float(np.max(np.abs(np.diff(times)-1/fs)))}

def features(x,fs,threshold=0):
    x=np.asarray(x,dtype=float); d=np.diff(x,axis=0); var=np.var(x,axis=0); dv=np.var(d,axis=0); ddv=np.var(np.diff(d,axis=0),axis=0); mob=np.sqrt(np.divide(dv,var,out=np.zeros_like(var),where=var>0)); dm=np.sqrt(np.divide(ddv,dv,out=np.zeros_like(dv),where=dv>0))
    return {'mav':np.mean(abs(x),axis=0),'rms':np.sqrt(np.mean(x*x,axis=0)),'iemg':np.sum(abs(x),axis=0)/fs,'variance':var,'waveform_length':np.sum(abs(d),axis=0),'zero_crossings':np.sum((x[:-1]*x[1:]<0)&(abs(d)>threshold),axis=0),'slope_sign_changes':np.sum((d[:-1]*d[1:]<0)&(abs(d[:-1])>threshold)&(abs(d[1:])>threshold),axis=0),'willison':np.sum(abs(d)>threshold,axis=0),'hjorth_activity':var,'hjorth_mobility':mob,'hjorth_complexity':np.divide(dm,mob,out=np.zeros_like(mob),where=mob>0)}

def spectrum(x,fs,band=(20,150)):
    if not 0<=band[0]<band[1]<=fs/2: raise ValueError('band exceeds Nyquist')
    f,p=signal.welch(x,fs=fs,axis=0,nperseg=min(len(x),256)); p=np.asarray(p); area=np.sum(p,axis=0); norm=np.divide(p,area,out=np.zeros_like(p),where=area>0); return {'frequencies':f,'psd':p,'mean_frequency':np.sum(f.reshape((-1,)+(1,)*(p.ndim-1))*norm,axis=0),'spectral_entropy':-np.sum(norm*np.log(norm+1e-30),axis=0),'band_power':np.trapezoid(p[(f>=band[0])&(f<=band[1])],f[(f>=band[0])&(f<=band[1])],axis=0)}
