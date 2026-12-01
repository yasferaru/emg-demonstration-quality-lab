"""Check one frozen generic-training recording; do not print typed text."""
from pathlib import Path
import hashlib,numpy as np
import modality_adapters as a
p=Path(__file__).parent/'reader_samples/more/emg2qwerty_train.hdf5';h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
assert h.hexdigest()=='93873883e9c66d725cb74372ed59ef86f9a26263ac823c0581d85e791939f564'
rec='2020-08-13-1597355141-keystrokes';r=a.emg2qwerty(p,rec);assert r['metadata']['sampling_rate_hz']==2000 and r['metadata']['participant']=='09456349' and r['metadata']['condition']=='on_keyboard';assert all(x.shape==(256,16) for x in r['modalities'].values()) and all(m.all() for m in r['metadata']['validity_masks'].values());assert np.all(np.diff(r['metadata']['timestamps']['values'])>0)
for kind in ('keystrokes','prompts'):
 e=a.emg2qwerty_events(p,rec,kind,count=3);assert len(e['events'])==3 and all('start' in x and 'end' in x for x in e['events']);print(kind,'source total',e['metadata']['total_events'])
print('bilateral EMG and distinct train event types checked')
