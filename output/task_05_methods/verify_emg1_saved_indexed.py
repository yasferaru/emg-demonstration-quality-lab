"""Recheck saved training MCAP message without a new network transfer."""
from pathlib import Path
import hashlib,json,h5py,numpy as np
import modality_adapters as a
P=Path(__file__).resolve().parent/'reader_samples/more';p=P/'emg1_raw_emg_message.json';v=json.loads(p.read_text())
assert v['recording']=='20260929_egox-005_060356_c7c94f56' and v['topic']=='/mudra/wristband_left/emg' and v['schema']=='mudra.Sample'
assert v['expected_etag']=='7983bc85c1c58ac9d4474a71289743ce-129' and v['bytes_transferred']<=32*1024*1024
r=a.emg1_raw_mudra_sample({'schema_name':v['schema'],'message_encoding':'json','topic':v['topic'],'data':json.dumps(v['payload']).encode()});assert r['signal'].shape==(3,) and r['metadata']['validity_masks']['finite'].all()
with h5py.File(P/'emg1_3ch-ego_extracted.hdf5') as f:
 g=f['bands/left/emg']; assert int(g['t_dev'][0])==v['payload']['t_dev'] and int(g['t_host_ns'][0])==v['payload']['t_host_ns'] and int(g['pkg_seq'][0])==v['payload']['pkg_seq']
 np.testing.assert_allclose(g['v'][0],r['signal'],rtol=1e-6,atol=1e-7)
print('saved indexed train message decodes and matches selected L1 row; local SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
