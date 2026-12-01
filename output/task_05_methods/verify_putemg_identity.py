from pathlib import Path
import modality_adapters as a
P=Path(__file__).parent/'reader_samples'
for path,kind,trajectory in [(P/'putemg.hdf5','emg_force','bias'),(P/'more/putemg_gestures.hdf5','emg_gestures','sequential')]:
 r=a.putemg_identity(path,'03');v=r['values'];c=r['metadata']['categories'];assert len(v['subject'])==256 and all(int(x)==3 for x in v['subject']);assert {c['type'][int(x)] for x in v['type']}=={kind} and {c['trajectory'][int(x)] for x in v['trajectory']}=={trajectory};print(kind,trajectory,'participant 03')
 try:a.putemg_identity(path,'04',count=1);raise AssertionError('identity mismatch accepted')
 except ValueError:pass
