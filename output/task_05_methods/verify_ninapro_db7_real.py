"""Verify one selected training-only DB7 MAT member."""
import hashlib,json
from pathlib import Path
import numpy as np
import modality_adapters as a
P=Path(__file__).resolve().parent;p=P/'reader_samples/more/ninapro_db7_s1_e1_a1.mat';src=json.loads((P/'reader_samples/more/ninapro_db7_source.json').read_text())
h=hashlib.sha256()
with p.open('rb') as f:
 for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
assert h.hexdigest()==src['sha256_local']
out=[]
for mod,width in [('emg',12),('acc',36),('gyro',36),('mag',36),('glove',18),('stimulus',1),('restimulus',1),('repetition',1),('rerepetition',1)]:
 r=a.ninapro_documented_mat(p,'ninapro_db7',mod,'train',count=256,max_file_bytes=700*1024*1024,max_elements=70000000)
 x=r['signal'];m=r['metadata'];assert m['participant']=='1' and m['recording']==p.name;assert x.shape==(256,width) and m['source_identifiers']=={'subject':[[1]],'exercise':[[1]]} and m['validity_masks']['finite'].shape==x.shape
 out.append({'dataset':'ninapro_db7','branch':'dataset','modality':mod,'shape':list(x.shape),'dtype':str(x.dtype),'finite':int(np.isfinite(x).sum()),'source_identifiers':m['source_identifiers'],'sampling_rate_hz':m['sampling_rate_hz'],'units':m['units'],'channel_metadata':m['channel_metadata'],'source_quality_mask':'not provided','semantics':m['semantics'],'sha256_local':h.hexdigest()})
(P/'Ninapro_DB7_Representative_Verification.json').write_text(json.dumps(out,indent=2)+'\n')
print('DB7 representative:',[(x['modality'],x['shape']) for x in out])
