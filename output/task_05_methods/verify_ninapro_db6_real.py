"""Verify one preselected training MAT member; no evaluation data."""
import hashlib,json
from pathlib import Path
import numpy as np
import modality_adapters as a
P=Path(__file__).resolve().parent;p=P/'reader_samples/more/ninapro_db6_s1_d1_t1.mat'
src=json.loads((P/'reader_samples/more/ninapro_db6_source.json').read_text())
assert hashlib.sha256(p.read_bytes()).hexdigest()==src['sha256_local']
result=[]
for mod,width in [('emg',16),('acc',48),('stimulus',1),('restimulus',1),('object',1),('reobject',1),('repetition',1),('rerepetition',1),('repetition_object',1)]:
 r=a.ninapro_documented_mat(p,'ninapro_db6',mod,'train',count=256,max_file_bytes=256*1024*1024,max_elements=70000000)
 x=r['signal'];m=r['metadata'];assert m['participant']=='1' and m['recording']==p.name; assert x.shape==(256,width) and m['source_identifiers']=={'subj':[[1]],'daytesting':[[1]],'time':[[1]]} and m['validity_masks']['finite'].shape==x.shape
 result.append({'dataset':'ninapro_db6','branch':'dataset','modality':mod,'shape':list(x.shape),'dtype':str(x.dtype),'finite':int(np.isfinite(x).sum()),'all_zero_columns_in_window':np.flatnonzero((x==0).all(axis=0)).tolist(),'source_identifiers':m['source_identifiers'],'sampling_rate_hz':m['sampling_rate_hz'],'units':m['units'],'channel_metadata':m['channel_metadata'],'source_quality_mask':'not provided','sha256_local':src['sha256_local']})
(P/'Ninapro_DB6_Representative_Verification.json').write_text(json.dumps(result,indent=2)+'\n')
print('DB6 representative:',[(x['modality'],x['shape']) for x in result])
