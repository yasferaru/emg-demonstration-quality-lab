from pathlib import Path
import h5py,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from emgqlab.paths import READER_SAMPLES_DIR, TIMESTAMP_SAMPLES_DIR
M=READER_SAMPLES_DIR/'more';out=TIMESTAMP_SAMPLES_DIR/'figures';out.mkdir(parents=True,exist_ok=True)
with h5py.File(M/'emg1_3ch-ego_extracted.hdf5') as f:
 g=f['bands/left/emg'];h=np.asarray(g['t_host_ns'][:5000]);d=np.asarray(g['t_dev'][:5000]);k=int(np.flatnonzero(np.diff(h)<0)[0]);start=max(0,k-80);end=min(len(h),k+81);idx=np.arange(start,end-1)
 fig,ax=plt.subplots(figsize=(10,4));ax.plot(idx,np.diff(h[start:end])*1e-6,label='host timestamps',lw=1);ax.plot(idx,np.diff(d[start:end])*1e-3,label='device ticks (nominal µs)',alpha=.8,lw=1);ax.axhline(0,color='black',lw=.7);ax.set(xlabel='Step index in selected clip',ylabel='Adjacent interval (ms)',title='EMG-1: host reversal near a packet boundary');ax.legend();fig.tight_layout();fig.savefig(out/'emg1_host_device_steps.png',dpi=160);plt.close(fig)
with h5py.File(M/'generic_neuromotor_wrist.hdf5') as f:t=np.asarray(f['data'].fields('time')[:300]);t=(t-t[0])*1000
with h5py.File(M/'generic_neuromotor_handwriting.hdf5') as f:u=np.asarray(f['data'].fields('time')[:300]);u=(u-u[0])*1000
fig,ax=plt.subplots(figsize=(10,4));ax.step(np.arange(len(t)),t,where='post',label='wrist stored timestamps');ax.plot(np.arange(len(u)),u,label='handwriting stored timestamps',alpha=.75);ax.set(xlabel='Sample index in each selected training file',ylabel='Elapsed timestamp (ms)',title='Neuromotor timestamp plateaus in a bounded interval');ax.legend();fig.tight_layout();fig.savefig(out/'neuromotor_plateaus.png',dpi=160);plt.close(fig)
