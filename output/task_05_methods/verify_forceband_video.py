from pathlib import Path
import hashlib
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/forceband_train_video'
files=[(str(p)+'.mp4','fc21a5c4716d2daa3dc138399a943879428ebf80a886384a7a7184b485b80be8'),(str(p)+'_timestamps.npy','ec5a875a2236eef2cebd59075e6b2362b5fe7b1bb401a81349a0819b911c5cd5'),(str(p)+'_meta.json','113fcfac73d265834a04eaa514f3f48cee4532e81ba37bd6729ba813e9915a5b')]
for f,sha in files:assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==sha
r=a.forceband_video(files[0][0],files[1][0],files[2][0],'2025-10-12-17-53-25');assert r['signal'].shape==(1,480,848,3) and r['metadata']['validity_masks']['timestamp_finite'].all();assert 0<r['metadata']['timestamps']['values'][0]<0.02
print('ForceBand training RGB frame and source capture timestamp verified')
