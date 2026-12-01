"""Verify one permitted training frame per visual tier; no evaluation samples."""
import pathlib,hashlib
import modality_adapters as a
P=pathlib.Path(__file__).resolve().parent/'reader_samples/more'
rec='emg_force-03-bias-2018-05-11-11-20-41-581'
for tier,sha,shape in [('576p','08d541e683209c68e09fcb24008dce912b01bdf4f29751abb240c2263e5c1d4e',(1,576,1024,3)),('1080p','2601c26ce4d00c755fb5907bc6e9eebfef857611a5d2123ce19fb06dd535cd7e',(1,1080,1920,3))]:
 p=P/f'putemg_train_{tier}.mp4'; assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
 r=a.putemg_video(p,rec,'03');assert r['signal'].shape==shape and r['signal'].dtype.name=='uint8' and r['metadata']['validity_masks']['decoded'].all()
rec='emg_gestures-11-sequential-2018-04-05-12-28-56-125';p=P/'putemg_train_depth.zip'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b53929b09995365efa72228425da8fce4735965f69f906e0974ca1b0080aa978'
r=a.putemg_depth(p,rec,'11',rec+'/depth_00000008.png');assert r['signal'].shape==(480,640) and r['signal'].dtype.name=='uint8' and r['metadata']['validity_masks']['depth'] is None
print('Three training visual samples verified; depth units and synchronization remain unknown')
