"""Verify release-estimated quality metadata on selected training records only."""
import hashlib,json
from pathlib import Path
import modality_adapters as a
P=Path(__file__).resolve().parent;D=P/'reader_samples/more'
def check(path,expected):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 assert h.hexdigest()==expected
 return h.hexdigest()
left=D/'emg1_ego_train_sensor_est.h5';h1=check(left,'01ddf1778f1393c44b796939a3d879042b5cdf2c04426b937728f1329fd907cd')
x=a.emg1_source_quality(left,'3ch-ego/extracted','20260929_egox-005_060356_c7c94f56',count=256);assert x['quality_windows']['left_rail'].shape==(256,3) and x['quality_windows']['right_gap_ms'].shape==(256,) and x['metadata']['validated'] is False and 'not independent' in x['metadata']['semantics'];assert 'bands' in x['metadata']['quality']
right=D/'emg1_8ch-mocap_full.hdf5';h2=check(right,'7ad4522f8363d973c6da2a187b5970146eca81a4b2336e2bf5fec30e7bd6c585')
y=a.emg1_source_quality(right,'8ch-mocap/full','OP-001/s003/01');assert len(y['metadata']['quality']['channels'])==8 and y['metadata']['emg_timing']['nominal_hz']==2000.0 and 'not independent' in y['metadata']['semantics'];
result={'3ch':{'sample_sha256':h1,'windows':256,'left_rail_shape':list(x['quality_windows']['left_rail'].shape),'validity':'source-derived QC flags; not hardware-saturation or clean reference truth'},'8ch':{'sample_sha256':h2,'channels':8,'nominal_emg_hz':y['metadata']['emg_timing']['nominal_hz'],'identity':y['metadata']['recording'],'validity':'source-derived QC flags; not hardware-saturation or clean reference truth'}}
(P/'final_audit/EMG1_Quality_Verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
